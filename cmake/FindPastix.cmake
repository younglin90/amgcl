# Finds PaStiX 5 or 6. The installation prefix (or, for PaStiX 5, the folder
# with the library and the header) may be given in CMAKE_PREFIX_PATH, or in the
# PASTIXDIR environment variable.
#
# Pastix_VERSION is the major version of the library.
#
# PaStiX 5 requires linking to a blas library, and to Scotch or Metis
# (partitioning and reordering tools). It is up to the user of this module to
# find these and link to them. PaStiX 6 only needs that when it is static.

if (NOT (Pastix_INCLUDES AND Pastix_LIBRARIES))
    find_path(Pastix_INCLUDES NAMES pastix.h
        PATHS $ENV{PASTIXDIR} PATH_SUFFIXES include)
    find_library(Pastix_LIBRARY pastix
        PATHS $ENV{PASTIXDIR} PATH_SUFFIXES lib)
    set(Pastix_LIBRARIES ${Pastix_LIBRARY})

    if (Pastix_LIBRARY AND EXISTS "${Pastix_INCLUDES}/pastix/config.h")
        # The matrix is passed to PaStiX 6 with help of the SPM library.
        find_library(Pastix_KERNELS_LIBRARY pastix_kernels
            PATHS $ENV{PASTIXDIR} PATH_SUFFIXES lib)
        find_library(Pastix_SPM_LIBRARY spm
            PATHS $ENV{PASTIXDIR} PATH_SUFFIXES lib)
        if (Pastix_KERNELS_LIBRARY AND Pastix_SPM_LIBRARY)
            list(APPEND Pastix_LIBRARIES
                ${Pastix_KERNELS_LIBRARY} ${Pastix_SPM_LIBRARY})
        else()
            set(Pastix_LIBRARIES Pastix_LIBRARIES-NOTFOUND)
        endif()
    endif()
endif()

if (EXISTS "${Pastix_INCLUDES}/pastix/config.h")
    set(Pastix_VERSION 6)
else()
    set(Pastix_VERSION 5)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
    Pastix DEFAULT_MSG Pastix_INCLUDES Pastix_LIBRARIES)

mark_as_advanced(Pastix_INCLUDES Pastix_LIBRARY Pastix_KERNELS_LIBRARY Pastix_SPM_LIBRARY)
