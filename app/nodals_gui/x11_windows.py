"""Locate an owned X11 desktop window; never attach an unrelated application."""
# SPDX-License-Identifier: MIT
from pathlib import Path


def process_group(pid):
    """Linux /proc stat, including process names with spaces or parentheses."""
    try:
        tail = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        return int(tail[2]), int(tail[3])  # pgrp, session
    except (OSError, ValueError, IndexError):
        return None


def find_window(display, session_pid, name='paraview'):
    """Only normal mapped windows whose PID belongs to our own new session."""
    from Xlib import X, Xatom, error
    root = display.screen().root
    def atom(s): return display.intern_atom(s)
    def prop(win, key, typ=X.AnyPropertyType):
        p = win.get_full_property(atom(key), typ)
        return None if p is None else p.value
    wins = prop(root, '_NET_CLIENT_LIST', Xatom.WINDOW)
    if wins is not None:
        windows = [display.create_resource_object('window', int(w)) for w in wins]
    else:
        windows = root.query_tree().children
    normal = atom('_NET_WM_WINDOW_TYPE_NORMAL')
    candidates = []
    for w in windows:
        try:
            pids = prop(w, '_NET_WM_PID', Xatom.CARDINAL)
            if pids is None or len(pids)!=1 or process_group(pids[0]) != (session_pid, session_pid):
                continue
            if w.get_attributes().map_state != X.IsViewable:
                continue
            types = prop(w, '_NET_WM_WINDOW_TYPE', Xatom.ATOM)
            if types is not None and normal not in types:
                continue
            if w.get_wm_transient_for() is not None:
                continue
            title = prop(w, '_NET_WM_NAME', atom('UTF8_STRING'))
            if isinstance(title, bytes): title = title.decode(errors='replace')
            elif title is None: title = w.get_wm_name() or ''
            classes = w.get_wm_class() or ()
            if name.lower() not in (str(title)+' '+str(classes)).lower():
                continue
            geo=w.get_geometry()
            if geo.width<350 or geo.height<250: continue
            candidates.append((geo.width*geo.height,int(w.id)))
        except (error.XError, OSError, UnicodeError):
            continue
    return max(candidates)[1] if candidates else None
