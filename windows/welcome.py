# SPDX-License-Identifier: GPL-3.0-or-later
"""Use only the standard library before the optional Python wheels are installed."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REQUIREMENTS=HERE/'requirements.txt'


def prompt(needs_packages):
    summary=('Install missing Python packages in the local .venv folder. ' if needs_packages else
             'The local Python packages are present. ')
    summary+=('Check Visual Studio, the Windows SDK, Microsoft MPI, NVIDIA CUDA, ParaView and optional FreeCAD. '
              'Setup will ask before opening any missing system installers.')
    try:
        import tkinter as tk
        root=tk.Tk()
        root.title('LiteSolve-A  |  Windows setup')
        root.iconbitmap(str(HERE/'Install-LiteSolve-A.ico'))
        root.configure(background='#0d2034')
        root.resizable(False,False)
        image=tk.PhotoImage(file=str(HERE/'setup.png'))
        tk.Label(root,image=image,bg='#0d2034').grid(row=0,column=0,rowspan=2,padx=(24,20),pady=24)
        tk.Label(root,text='LiteSolve-A',fg='white',bg='#0d2034',font=('Segoe UI',20,'bold')
                 ).grid(row=0,column=1,sticky='sw',pady=(20,0))
        tk.Label(root,text='WINDOWS BETA     /     x64',fg='#69d9ea',bg='#0d2034',font=('Segoe UI',10,'bold')
                 ).grid(row=1,column=1,sticky='nw',pady=(2,18))
        tk.Label(root,text=summary,justify='left',wraplength=405,font=('Segoe UI',11),bg='#0d2034',
                 fg='white').grid(row=2,column=0,columnspan=2,sticky='w',padx=25,pady=(2,20))
        buttons=tk.Frame(root,bg='#0d2034')
        buttons.grid(row=3,column=0,columnspan=2,sticky='e',padx=24,pady=(0,25))
        accepted=False
        def accept():
            nonlocal accepted
            accepted=True
            root.destroy()
        tk.Button(buttons,text='Cancel',command=root.destroy,relief='flat',padx=15,pady=6,
                  bg='#233c53',fg='white',font=('Segoe UI',10)).pack(side='left',padx=10)
        go=tk.Button(buttons,text='Check and install',command=accept,relief='flat',padx=17,pady=6,
                     bg='#68dbea',fg='#0d2034',font=('Segoe UI',10,'bold'))
        go.pack(side='left')
        root.bind('<Escape>',lambda _: root.destroy())
        root.update_idletasks()
        x=max(0,(root.winfo_screenwidth()-root.winfo_reqwidth())//2)
        y=max(0,(root.winfo_screenheight()-root.winfo_reqheight())//2)
        root.geometry(f'+{x}+{y}')
        root.lift()
        root.mainloop()
        return accepted
    except (ImportError,OSError,RuntimeError) as err:
        print('Using console setup.',err)
    except Exception as err:
        # A stock Python distribution can also have Tcl with no Tk runtime.
        if type(err).__name__!='TclError':
            raise
        print('Using console setup.',err)
    print(summary)
    return input('Check and install? [y/N] ').lower().strip() in ('yes','y')


def main():
    if sys.platform!='win32' or sys.maxsize<=2**32 or not (3,11)<=sys.version_info[:2]<=(3,13):
        raise RuntimeError('Use 64-bit Python 3.11 through 3.13 on Windows.')
    if sys.prefix==sys.base_prefix:
        raise RuntimeError('Run Setup-Windows.cmd to use the isolated environment.')
    pip=[sys.executable,'-m','pip','--disable-pip-version-check']
    install=[*pip,'install','--only-binary=:all:','-r',str(REQUIREMENTS)]
    need=subprocess.run([*install,'--dry-run','--no-index'],stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL).returncode!=0
    if not prompt(need):
        return 2
    if need:
        if subprocess.run([*pip,'--version']).returncode:
            subprocess.run([sys.executable,'-m','ensurepip','--upgrade'],check=True)
        subprocess.run(install,check=True)
    subprocess.run([*pip,'check'],check=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
