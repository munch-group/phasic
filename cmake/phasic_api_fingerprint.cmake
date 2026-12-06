# Refactor phase 0c (G5, core-ssot-p0c-core-fixes-plan.md section 4.1).
# Writes OUT = the bytes of SRC unchanged, a newline if SRC does not end with
# one, then ONE line
#   // phasic-api-fingerprint: sha256=<hex> validators=<0|1>
# so cppimport modules that list the installed phasiccpp.cpp as a source
# rebuild when any installed header changes (their checksum covers the
# sources, not the headers). No #line directive: __FILE__ and line numbers in
# messages stay as they are.
#
# The fingerprint is sha256 over the lines "<relative path> <sha256 of file>\n"
# for the files in HASHED (|-separated, relative to ROOT), in that order.
# Usage: cmake -DSRC=... -DOUT=... -DROOT=... -DHASHED=a|b|c -DVALIDATORS=0|1 -P this
foreach(v SRC OUT ROOT HASHED VALIDATORS)
    if(NOT DEFINED ${v})
        message(FATAL_ERROR "phasic_api_fingerprint: ${v} not set")
    endif()
endforeach()
string(REPLACE "|" ";" _files "${HASHED}")
set(_acc "")
foreach(f IN LISTS _files)
    file(SHA256 "${ROOT}/${f}" _h)
    string(APPEND _acc "${f} ${_h}\n")
endforeach()
string(SHA256 _fp "${_acc}")

get_filename_component(_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_dir}")
# byte-exact copy: the source has many semicolons (CMake lists) and mixed
# line endings, so it is never read into a variable
file(COPY_FILE "${SRC}" "${OUT}")
file(SIZE "${SRC}" _sz)
if(_sz GREATER 0)
    math(EXPR _last "${_sz} - 1")
    file(READ "${SRC}" _tail OFFSET ${_last} LIMIT 1 HEX)
else()
    set(_tail "")
endif()
if(NOT _tail STREQUAL "0a")
    file(APPEND "${OUT}" "\n")
endif()
file(APPEND "${OUT}" "// phasic-api-fingerprint: sha256=${_fp} validators=${VALIDATORS}\n")
