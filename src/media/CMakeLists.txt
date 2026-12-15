# The prebuilt Windows vcpkg FFmpeg tree ships without the png decoder, so a native PNG
# path (png_decode.cpp, gated on INFERNIX_MEDIA_NATIVE_PNG) decodes PNG directly via zlib
# from the same tree. Cross-platform builds use system FFmpeg (which includes png) and
# skip the native path. JPEG images decode through libjpeg(-turbo) on every platform
# (jpeg_decode.cpp), so their pixels equal Pillow's.
set(_infernix_media_sources decode/decode.cpp decode/jpeg_decode.cpp decode/resize.cpp)
if(WIN32)
  list(APPEND _infernix_media_sources decode/png_decode.cpp)
endif()
add_library(infernix_media_decode STATIC
  ${_infernix_media_sources}
)
infernix_internal_includes(infernix_media_decode)
target_link_libraries(infernix_media_decode PRIVATE ${INFERNIX_FFMPEG_TARGET} JPEG::JPEG)
if(WIN32)
  add_library(infernix_zlib INTERFACE)
  set_target_properties(infernix_zlib PROPERTIES
    INTERFACE_LINK_LIBRARIES "${FFMPEG_VCPKG_TREE}/lib/z.lib")
  target_link_libraries(infernix_media_decode PRIVATE infernix_zlib)
  target_compile_definitions(infernix_media_decode PUBLIC INFERNIX_MEDIA_NATIVE_PNG)
endif()

add_library(infernix_media_encode STATIC
  encode/png_encode.cpp
)
infernix_internal_includes(infernix_media_encode)
if(WIN32)
  # The encoder compresses IDAT with the same zlib the decoder inflates with; without it the
  # encoder still emits a valid PNG through stored DEFLATE blocks. PUBLIC because the encoder
  # test asserts on the compressed size and must be able to ask whether this build compresses.
  target_link_libraries(infernix_media_encode PRIVATE infernix_zlib)
  target_compile_definitions(infernix_media_encode PUBLIC INFERNIX_MEDIA_ZLIB_ENCODER)
  # The tag's infernix_zlib names only z.lib: the decoder reaches zlib.h through the FFmpeg
  # import's interface, and this target links no FFmpeg, so the encoder names the header's
  # own directory.
  target_include_directories(infernix_media_encode PRIVATE "${FFMPEG_VCPKG_TREE}/include")
endif()

# PDF documents (pdf/pdf.cpp) through PDFium when the configure found it (cmake/Dependencies.cmake); without it
# the same interface refuses every document.
add_library(infernix_media_pdf STATIC pdf/pdf.cpp)
infernix_internal_includes(infernix_media_pdf)
if(INFERNIX_HAVE_PDFIUM)
  target_link_libraries(infernix_media_pdf PRIVATE pdfium)
  target_compile_definitions(infernix_media_pdf PRIVATE INFERNIX_HAVE_PDFIUM)
endif()
