// POST /v1/images/generations, POST /v1/images/edits and GET /v1/images/<id>: the synchronous image routes,
// as the image lane's own handlers (ImageModule). The pipeline's presence is checked first, then wire
// parsing and the model value-equality gate run before the ImageGenerationService, which owns the interlude,
// the job lifecycle and the failure mapping; the response is the OpenAI images object. This is the lane's
// wire half: src/serve/CMakeLists.txt compiles the file only through src/serve/image_lane.sources.cmake,
// which it includes only when INFERNIX_IMAGE is ON. With the flag off these routes are nobody's, and
// plugins/image/serve/image_module.h keeps the plain server's whole answer for that build.
//
// The two routes are one handler with one flag: they differ in exactly one rule (an edit requires its
// reference), and everything else - the 503 that stands in front of the parsing until the pipeline is
// attached, the parse order, the model gate, the response shape - must not be able to drift between
// them. The multipart half of the
// edit contract is translated here, into the same JSON document the JSON route parses, so a validation
// rule cannot exist on one wire shape and be missing from the other.
#include "serve/http_server.h"

// The lane the two routes belong to: their handlers are members of ImageModule, and this is the file that
// holds the wire half of them (prompt_enhance_word + image_outcome_word come from the chat tool, the same
// words the client-facing attempts use, so the two readers cannot disagree).
#include "image/serve/image_module.h"
#include "image/serve/chat_image_tool.h"
#include "serve/http_transport.h"
#include "serve/image_generation_service.h"
#include "serve/openai_common.h"
#include "serve/openai_images.h"
#include "serve/request_validation.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <span>
#include <vector>
#include <string_view>
#include <system_error>

namespace infernix::serve {
namespace {

[[nodiscard]] bool is_unsigned_integer(std::string_view text) {
    return !text.empty() &&
           std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// The file part's bytes are the picture; the parser speaks base64, which is also what the JSON route
// takes, so the two shapes converge here rather than two pages deeper in.
[[nodiscard]] std::string bytes_to_base64(const std::string& bytes) {
    return base64_encode_bytes(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

} // namespace

void write_image_not_configured(httplib::Response& res, std::string_view route,
                                JsonlRequestLog& log) {
    const ApiError not_configured{.status  = 503,
                                  .type    = "server_error",
                                  .message = "the image pipeline is not configured",
                                  .code    = "image_generation_not_configured"};
    // The route's own facts, and only those: the request fields belong to the parser that settles them,
    // and no parser runs here. See the declaration -- this answer reads no body and no contract, which is
    // what keeps an unconfigured process's 503 from becoming a division by zero on a zero grid.
    ImageJobLogRecord record;
    record.source      = "images_route";
    record.protocol    = std::string(route);
    record.outcome     = "not_configured";
    record.stage       = "configured";
    record.code        = not_configured.code;
    record.message     = not_configured.message;
    record.http_status = not_configured.status;
    log.write_image_job(record);
    write_openai_error(res, not_configured);
}

RequestJson edit_body_from_multipart(const MultipartEditParts& parts,
                                      const infernix::image::FamilyConstants& constants) {
    RequestJson body = RequestJson::object();
    // The same cap the JSON parser enforces, measured against the same contract, in the same words:
    // the two wire shapes of one route refuse the same requests.
    const std::string reference_cap_text = std::to_string(constants.maximum_references);

    // Every reference the form carries, in the order it arrived. The two halves of a multipart body
    // are separate containers in the wire library, so the order is text parts first and then file
    // parts; what has to survive is the SET and each picture's own bytes, which is what the model
    // reads. Collapsing them to the last one -- which is what a one-slot route did -- is a picture
    // quietly dropped, and a client that sent two did not ask for one.
    std::vector<std::string> references;

    // Text parts, in the order the client sent them. A repeated name is the client's ambiguity and the
    // first occurrence wins - the same choice a JSON object makes when it cannot hold two keys.
    for (const auto& [name, value] : parts.fields) {
        if (body.contains(name)) { continue; }
        if (name == "image") {
            // Some clients post the reference as a text field holding the base64 rather than as a file.
            // It is the same picture; refusing the shape because it arrived in the other half of the
            // form would be a wire rule with no reason behind it.
            if (references.size() >= constants.maximum_references) {
                bad_request("image accepts at most " + reference_cap_text + " reference images",
                            "image", "image_count_invalid");
            }
            references.push_back(value);
            continue;
        }
        // Numbers stay numbers, so a client that sends steps=abc gets the ordinary value error from the
        // parser instead of a type error that hides what it meant.
        if ((name == "n" || name == "seed" || name == "steps") && is_unsigned_integer(value)) {
            std::uint64_t parsed = 0;
            const auto result    = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (result.ec == std::errc{} && result.ptr == value.data() + value.size()) {
                body[name] = parsed;
                continue;
            }
        }
        if (name == "true_cfg_scale") {
            try {
                std::size_t used   = 0;
                const double scale = std::stod(value, &used);
                if (used == value.size()) {
                    body[name] = scale;
                    continue;
                }
            } catch (const std::exception&) {
                // Not a number: fall through and let the parser report it as one.
            }
        }
        // The contract's one boolean arm. `prompt_enhance` is the field the edit takes as a JSON boolean,
        // or as the string "auto" (src/serve/openai_images.cpp:255-264), and a form field is text. Left a
        // string, the parser refuses the whole request with 400 prompt_enhance must be a boolean or
        // "auto": the enhanced edit -- the request the prompt enhancer exists for -- becomes unservable in
        // exactly the shape the OpenAI SDK posts, while the identical JSON body is accepted. Only the two
        // words the arm means are typed; any other text stays text and the parser gives its own refusal,
        // naming the field, which is what keeps a client's typo from becoming a quiet "on".
        if (name == "prompt_enhance" && (value == "true" || value == "false")) {
            body[name] = (value == "true");
            continue;
        }
        body[name] = value;
    }

    // File parts. `image` is a reference. `mask` gets its own error rather than being ignored: a
    // masked edit answered with an unmasked picture is the dropped-parameter failure this module's key
    // whitelist exists to prevent, and there is no mask input in this pipeline to honor it with.
    for (const auto& [name, bytes] : parts.files) {
        if (name == "mask") {
            bad_request("this image pipeline has no mask input; edit by instruction", "mask",
                        "image_mask_not_supported");
        }
        if (name != "image") {
            bad_request("unsupported file field: " + name, name, "image_unsupported_file_field");
        }
        if (references.size() >= constants.maximum_references) {
            bad_request("image accepts at most " + reference_cap_text + " reference images",
                        "image", "image_count_invalid");
        }
        references.push_back(bytes_to_base64(bytes));
    }

    // One reference goes out as the plain string a single-picture client sends; more goes out as the
    // family's list form. Both are shapes the JSON route already parses, so the two wire shapes stay
    // one contract rather than two rules that can drift. No reference at all is left ABSENT on
    // purpose: the "this route is an edit" refusal belongs to parse_openai_images_edit_request, which
    // gives it its own error code.
    if (references.size() == 1) {
        body["image"] = references.front();
    } else if (!references.empty()) {
        RequestJson list = RequestJson::array();
        for (const std::string& one : references) { list.push_back(one); }
        body["image"] = std::move(list);
    }
    return body;
}

RequestJson ImageModule::run_image_job(const OpenAIImagesRequest& request,
                                       std::string_view artifact_url_base, std::string_view source,
                                       std::string_view protocol, std::string correlation) const {
    ImageJobLogRecord record;
    record.source       = std::string(source);
    record.protocol     = std::string(protocol);
    record.correlation  = std::move(correlation);
    record.model        = request.model;
    record.size         = std::to_string(request.width) + "x" + std::to_string(request.height);
    record.steps        = request.steps;
    record.seed         = request.seed;
    record.image_count  = request.images.size();
    record.prompt_bytes = request.prompt.size();
    // Sizes only. A reference is the user's photograph and up to 16 MB of base64; a log line is not
    // where it belongs, and it is exactly what a log outlives a request by.
    record.image_bytes.reserve(request.images.size());
    for (const std::string& reference : request.images) { record.image_bytes.push_back(reference.size()); }
    record.prompt_enhance = prompt_enhance_word(request.prompt_enhance);

    const auto started = std::chrono::steady_clock::now();
    const auto elapsed = [started] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - started)
            .count();
    };
    // The ask goes to the file BEFORE the draw, not only with its ending. Every row below is terminal, so a
    // serve that dies mid-draw (the 2026-12-31 11:16 crash: no image_job row for the instance at all) left no
    // witness of the canvas it was drawing, and an operator reading the file during a two-minute draw saw
    // nothing. This is the picture route's twin of `request_start`: an orphaned `started` with no row after
    // it IS the finding -- in flight, or lost -- and the terminal rows keep carrying the same record's fields.
    // `duration_ms`, `job_id` and the error half stay unset here because the ending has not happened: the
    // formatter writes them only when they have a value (request_log.cpp:1143-1152).
    record.outcome = "started";
    request_log_.write_image_job(record);
    try {
        RequestJson response = service_->generate(request, unix_time_now(), artifact_url_base);
        record.outcome     = "succeeded";
        record.duration_ms = elapsed();
        if (const auto field = response.find("prompt_enhance_outcome");
            field != response.end() && field->is_string()) {
            record.enhancer_outcome = field->get<std::string>();
        }
        // The OpenAI images object names a picture by URL alone, so the stored id comes back off the
        // URL's last segment -- the same reading the chat tool does, from the same builder.
        if (const auto data = response.find("data"); data != response.end() && data->is_array() &&
                                                     !data->empty()) {
            if (const auto url = data->front().find("url");
                url != data->front().end() && url->is_string()) {
                const std::string value = url->get<std::string>();
                const auto slash        = value.find_last_of('/');
                if (slash != std::string::npos) { record.job_id = value.substr(slash + 1); }
            }
            // The route names a canvas only when the card made it differ from the one that was sent, so
            // finding one here means this draw was the largest the card could hold. `size` becomes what
            // was drawn and `size_asked` keeps what was sent: a line that showed only one of the two
            // would leave an operator asking whether the client ever asked for 768.
            if (const auto size = data->front().find("size");
                size != data->front().end() && size->is_string()) {
                record.size_asked = record.size;
                record.size       = size->get<std::string>();
            }
        }
        request_log_.write_image_job(record);
        return response;
    } catch (const ApiException& exception) {
        record.duration_ms = elapsed();
        record.code        = exception.error().code;
        record.message     = exception.error().message;
        record.http_status = exception.error().status;
        // The same word the client's attempt carries for this same exception: a 503 from the admission
        // gate is a refusal the caller can change, not a broken server. A >= 500 rule here used to
        // write "failed" for image_vram_insufficient while image_tool_attempts said "refused".
        record.outcome     = image_outcome_word(exception.error().status);
        record.stage       = "service";
        request_log_.write_image_job(record);
        throw;
    } catch (const std::exception& exception) {
        record.duration_ms = elapsed();
        record.outcome     = "failed";
        record.code        = "image_generation_failed";
        record.message     = exception.what();
        record.stage       = "service";
        request_log_.write_image_job(record);
        throw;
    }
}

void ImageModule::handle_images(const httplib::Request& req, httplib::Response& res,
                                bool require_reference, std::string_view chat_model_id) const {
    const std::string_view route = require_reference ? "/v1/images/edits" : "/v1/images/generations";
    // The unconfigured answer is FIRST: before the body is parsed, before the model gate, and reading
    // neither the request nor a contract. The parsers below validate against the family this process
    // serves, and a lane with no pipeline has none: the all-zero contract family_constants() hands back
    // would put a 0-wide lattice and a [0, 0] dimension range in front of the size gate, where a side of 0
    // passes the range and is then taken modulo the grid -- an integer division by zero in the request
    // path, where the documented answer is the 503. It stays the 503 for every body, a malformed one and a
    // wrong model name included: what this process can serve is a fact about the process. And it is the
    // answer of a build that HAS the lane (INFERNIX_IMAGE=ON) and was started without --image-artifact; a
    // build with the flag off has no route to answer at all, because nothing registered one.
    if (service_ == nullptr) {
        write_image_not_configured(res, route, request_log_);
        return;
    }
    OpenAIImagesRequest request;
    try {
        if (require_reference && req.is_multipart_form_data()) {
            MultipartEditParts parts;
            for (const auto& field : req.form.fields) {
                parts.fields.emplace_back(field.first, field.second.content);
            }
            for (const auto& file : req.form.files) {
                parts.files.emplace_back(file.first, file.second.content);
            }
            // The route's parser validates against the family this process serves -- the same contract
            // /v1/capabilities answers with, read from the same object.
            request = parse_openai_images_edit_request(
                edit_body_from_multipart(parts, family_constants()), family_constants());
        } else if (require_reference) {
            request = parse_openai_images_edit_request(parse_json_body(req), family_constants());
        } else {
            request = parse_openai_images_request(parse_json_body(req), family_constants());
        }
        // Either public id names this process: the image resource's own id, or the chat id every
        // client already sends (one process, one routeable image pipeline).
        validate_openai_model(request.model, {chat_model_id, advertised_model_id()});
    } catch (const ApiException& exception) {
        // Refused before the service ever saw it, which is the one failure run_image_job cannot
        // witness -- and the one the operator asked about most, because a canvas the parser will not
        // take (image_size_invalid) disappears without a trace while the picture never gets drawn.
        ImageJobLogRecord record;
        record.source   = "images_route";
        record.protocol = std::string(route);
        record.outcome  = image_outcome_word(exception.error().status);
        record.stage    = "parse";
        record.code     = exception.error().code;
        record.message  = exception.error().message;
        record.http_status = exception.error().status;
        request_log_.write_image_job(record);
        write_openai_error(res, exception.error());
        return;
    }
    try {
        const RequestJson response =
            run_image_job(request, artifact_url_base(req, options_), "images_route", route);
        res.set_content(response.dump(-1, ' ', false, RequestJson::error_handler_t::replace),
                        "application/json");
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    }
}

void ImageModule::handle_image_artifact(const httplib::Request& req, httplib::Response& res) const {
    const std::string id             = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const std::filesystem::path path = generated_image_path(id);
    std::ifstream input(path, std::ios::binary);
    if (!path.empty() && input) {
        std::string body{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        if (input.bad()) { body.clear(); }
        if (!body.empty()) {
            res.set_header("Cache-Control", "no-store");
            res.set_content(std::move(body), "image/png");
            return;
        }
    }
    // No picture file yet (or never): a stored job still answers with its status object, so a
    // client polling an id can watch an in-flight generation instead of seeing 404.
    if (service_ != nullptr) {
        if (const auto status = service_->job_status_json(id); !status.is_null()) {
            res.set_header("Cache-Control", "no-store");
            res.set_content(status.dump(), "application/json");
            return;
        }
    }
    write_openai_error(res, ApiError{.status  = 404,
                                     .type    = "invalid_request_error",
                                     .message = "image '" + id + "' not found",
                                     .param   = "id",
                                     .code    = "image_not_found"});
}

} // namespace infernix::serve
