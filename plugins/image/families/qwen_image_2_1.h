#pragma once

// The Qwen-Image-2.1 picture family: the one implementation this build can run, and the only file
// set that names the checkpoint's geometry, its artifact components and its pipeline calls. Serve
// reaches it through infernix/image/family.h's switch, never by including anything here; a request
// that needs these steps goes through the family's prepare/need/execute pointers, so a second family
// is a new file in this directory plus one case in that switch, and no shared code learns its name.

#include "infernix/image/family.h"

namespace infernix::image {

// The shipped family, built once. Its constants are the numbers /v1/capabilities advertises and the
// limits the protocol validates against; its three steps are the host prepare, the artifact-priced
// VRAM need and the device work.
[[nodiscard]] const ImageFamily& qwen_image_2_1_family();

} // namespace infernix::image
