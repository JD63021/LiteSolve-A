// SPDX-License-Identifier: GPL-3.0-or-later
// Keep the Windows SDK macros out of the element, MPI and CUDA headers.
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <string>
#include <stdexcept>
#include <filesystem>

void lite_working_set(long long& current, long long& peak) {
    PROCESS_MEMORY_COUNTERS data{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &data, sizeof(data)))
        throw std::runtime_error("GetProcessMemoryInfo failed");
    current = static_cast<long long>(data.WorkingSetSize / 1024);
    peak = static_cast<long long>(data.PeakWorkingSetSize / 1024);
}

std::string lite_worker_directory() {
    int argc = 0;
    auto argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv || argc < 2) throw std::runtime_error("Missing MPI case directory");
    auto directory = std::filesystem::path(argv[1]).u8string();
    LocalFree(argv);
    return directory;
}
