// The image lane's DiT block host cache reports what it BECAME, per job: pinned, pageable, required.
//
// One aggregate "allocated" number cannot answer the only question that decides the picture's speed:
// is the whole cache page-locked? A pageable source forces cudaMemcpyAsync through a driver-side
// bounce that cannot overlap compute, so a cache that is mostly pageable turns the copy stream into
// the DiT loop's critical path (measured on the deployed engine: 195 of the cache's objects pageable,
// the loop 204.8 s of a 231.3 s job). The lane's answer today is a count of unpinned objects in the
// timing line; the count alone cannot tell a fully covered cache from one that asked for more than
// the machine can pin. These rows gate the three quantities separately, and the pin result is
// injected, so the suite runs with no CUDA context, no artifact and no server.
#include "models/qwen_image/image_device_util.h"

#include <cstddef>
#include <iostream>
#include <utility>

namespace {

using infernix::models::qwen_image::host_cache_accounting;
using infernix::models::qwen_image::HostCacheAccounting;
using infernix::models::qwen_image::PinnedBytes;
using infernix::models::qwen_image::reset_host_cache_accounting;
using infernix::models::qwen_image::set_host_cache_required;

int failures = 0;
void check(bool condition, const char* what) {
    std::cout << (condition ? "ok: " : "FAIL: ") << what << '\n' << std::flush;
    if (!condition) { ++failures; }
}

// A fully pinned cache is the condition the performance claim rests on.
void test_all_pinned_is_complete() {
    reset_host_cache_accounting();
    set_host_cache_required(256);
    PinnedBytes a;
    a.alloc_for_test(128, /*pin_ok=*/true);
    PinnedBytes b;
    b.alloc_for_test(128, /*pin_ok=*/true);
    const HostCacheAccounting& s = host_cache_accounting();
    check(s.objects == 2 && s.pinned_objects == 2 && s.pageable_objects == 0,
          "two page-locked objects: nothing pageable");
    check(s.pinned_bytes == 256 && s.pageable_bytes == 0 && s.failed_bytes == 0,
          "all of the cache's bytes are counted as pinned");
    check(s.required_bytes == 256, "the lane's own request is recorded beside the result");
    check(s.complete(), "a cache that got every byte it asked for is complete");
}

// One object that fell back is enough to lose the overlap: the accounting says so, and the
// completion flag is not a byte ratio that a mostly-pinned cache can pass.
void test_one_pageable_object_is_not_complete() {
    reset_host_cache_accounting();
    set_host_cache_required(300);
    PinnedBytes a;
    a.alloc_for_test(100, /*pin_ok=*/true);
    PinnedBytes b;
    b.alloc_for_test(100, /*pin_ok=*/false);
    PinnedBytes c;
    c.alloc_for_test(100, /*pin_ok=*/false);
    const HostCacheAccounting& s = host_cache_accounting();
    check(s.objects == 3 && s.pinned_objects == 1 && s.pageable_objects == 2,
          "the two fallbacks are counted as pageable objects");
    check(s.pinned_bytes == 100 && s.pageable_bytes == 200,
          "the bytes follow the objects, so the ratio is visible");
    check(s.required_bytes == 300 && s.failed_bytes == 0,
          "the request was satisfiable, so nothing failed");
    check(!s.complete(), "one pageable object is enough to lose the overlap");
}

// The lane's own reset: a second job starts from zero, so a picture never reports the previous
// picture's pinned bytes. Moving a PinnedBytes hands its bytes to the new owner and does not
// double-count them.
void test_reset_and_move_account_once() {
    reset_host_cache_accounting();
    set_host_cache_required(64);
    PinnedBytes a;
    a.alloc_for_test(64, /*pin_ok=*/true);
    {
        PinnedBytes moved = std::move(a);   // same bytes, new owner: one set of objects
        check(host_cache_accounting().objects == 1 && host_cache_accounting().pinned_bytes == 64,
              "a moved PinnedBytes accounts its bytes once, not twice");
        (void)moved;
    }
    check(host_cache_accounting().objects == 1 && host_cache_accounting().pinned_bytes == 64,
          "the bytes stay accounted after the moved-from owner dies");

    reset_host_cache_accounting();
    const HostCacheAccounting& fresh = host_cache_accounting();
    check(fresh.objects == 0 && fresh.pinned_bytes == 0 && fresh.pageable_bytes == 0,
          "the reset empties the counts, so a picture never reports its predecessor's cache");
    check(fresh.required_bytes == 0 && fresh.failed_bytes == 0, "the reset empties the request too");
}

// An object that got neither pinned nor plain memory is a failure of its own kind, not pageable:
// the job that cannot allocate must be distinguishable from the job that runs slowly.
void test_failed_bytes_are_not_pageable() {
    reset_host_cache_accounting();
    set_host_cache_required(200);
    PinnedBytes a;
    a.alloc_for_test(100, /*pin_ok=*/false, /*plain_ok=*/false);   // both routes refused
    PinnedBytes b;
    b.alloc_for_test(100, /*pin_ok=*/true);
    const HostCacheAccounting& s = host_cache_accounting();
    check(s.failed_bytes == 100 && s.pageable_bytes == 0 && s.pinned_bytes == 100,
          "an object with no memory at all is a failure, never pageable");
    check(s.objects == 2 && s.pinned_objects == 1 && s.pageable_objects == 0,
          "the failed object is counted, so the object totals add up");
    check(!s.complete(), "a job that could not allocate is not complete");
}

} // namespace

int main() {
    test_all_pinned_is_complete();
    test_one_pageable_object_is_not_complete();
    test_reset_and_move_account_once();
    test_failed_bytes_are_not_pageable();
    std::cout << (failures == 0 ? "IMAGE_HOST_CACHE_ACCOUNTING_TEST: PASS"
                                : "IMAGE_HOST_CACHE_ACCOUNTING_TEST: FAIL")
              << " (" << failures << ")\n";
    return failures == 0 ? 0 : 1;
}
