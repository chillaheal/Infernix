#pragma once

// The shared progress state of one in-flight image job, as the serving layer names it. It is NOT a
// serving-side record: it is the image layer's own (include/infernix/image/job_progress.h), and this file
// is the serve-side name for that one type.
//
// The reason it is one type and not two copies: the family's device step reports the pipeline's units
// through it, the pipeline's step hook writes it, the job store owns it, and the streaming handlers'
// heartbeat ticker is a lock-free reader that raises `stalled` -- the only writer of that flag. The units
// a watchdog measures have ONE reading (infernix/image/job_helpers.h says the same of the 0-100 adapter),
// and a struct of the same shape on the serving side is a second reading of the same numbers: the two
// drift the first time a step is counted anywhere, and the drift shows up as a stalled job that was
// never wedged, which is the failure the 2026-11-01 keepalive taskkill came out of.
//
// The doc comments (what `armed` gates and why, what advance() returns once a stall is set) live with the
// type.

#include "infernix/image/job_progress.h"

namespace infernix::serve {

using infernix::image::ImageJobProgress;
using infernix::image::progress_clock_now;

} // namespace infernix::serve
