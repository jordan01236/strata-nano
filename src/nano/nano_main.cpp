#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb/stb_image.h"
#include "vendor/httplib.cpp"

extern "C" int strata_nano_cli_main(int argc, char** argv);

int main(int argc, char** argv) {
    return strata_nano_cli_main(argc, argv);
}
