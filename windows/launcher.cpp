// SPDX-License-Identifier: GPL-3.0-or-later
// A relocatable native launcher for this installation's isolated Qt environment.
#include <windows.h>
#include <filesystem>
#include <string>
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    wchar_t name[32768];
    DWORD n=GetModuleFileNameW(nullptr,name,32768);
    if(!n || n>=32768) return 1;
    auto home=std::filesystem::path(name).parent_path();
    auto python=home/L".venv"/L"Scripts"/L"python.exe";
    auto app=home/L"app";
    SetEnvironmentVariableW(L"PYTHONUTF8",L"1");
    SetEnvironmentVariableW(L"PYTHONPATH",nullptr);
    SetEnvironmentVariableW(L"PYTHONHOME",nullptr);
    SetEnvironmentVariableW(L"QT_QPA_PLATFORM",L"windows");
    std::wstring cmd=L"\""+python.wstring()+L"\" -u -X utf8 -m nodals_gui";
    STARTUPINFOW start{};
    start.cb=sizeof(start);
    PROCESS_INFORMATION child{};
    if(!CreateProcessW(python.c_str(),cmd.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                       nullptr,app.c_str(),&start,&child)) {
        MessageBoxW(nullptr,L"Could not start Python. Run Setup-Windows.cmd from the extracted folder.",
                    L"LiteSolve-A",MB_ICONERROR);
        return 1;
    }
    CloseHandle(child.hThread);
    WaitForSingleObject(child.hProcess,INFINITE);
    DWORD rc=1;
    GetExitCodeProcess(child.hProcess,&rc);
    CloseHandle(child.hProcess);
    if(rc) MessageBoxW(nullptr,L"LiteSolve-A exited with an error. Run LiteSolve-A.cmd for the console log.",
                       L"LiteSolve-A",MB_ICONERROR);
    return static_cast<int>(rc);
}
