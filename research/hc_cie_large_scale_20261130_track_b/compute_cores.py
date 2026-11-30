"""Choose one logical CPU per physical Windows performance core."""
import ctypes
from ctypes import wintypes
import json
import platform


def core_sets():
    if platform.system() != "Windows":
        return []
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    entries = api.GetSystemCpuSetInformation
    entries.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                        wintypes.HANDLE, wintypes.ULONG]
    amount = wintypes.DWORD()
    entries(None, 0, ctypes.byref(amount), None, 0)
    data = (ctypes.c_ubyte * amount.value)()
    if not entries(data, amount, ctypes.byref(amount), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    address, out = 0, []
    while address < amount.value:
        size = int.from_bytes(bytes(data[address:address + 4]), "little")
        group = int.from_bytes(bytes(data[address + 12:address + 14]), "little")
        if not size:
            raise RuntimeError("Windows returned a zero-size CPU-set item")
        out.append(dict(group=group, logical=int(data[address + 14]), core=int(data[address + 15]),
                        efficiency=int(data[address + 18])))
        address += size
    return out


def affinity(mask=None):
    if platform.system() != "Windows":
        return None
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = wintypes.HANDLE
    handle = api.GetCurrentProcess()
    api.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.POINTER(ctypes.c_size_t)]
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not api.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if mask is None:
        return hex(process.value)
    api.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    if not api.SetProcessAffinityMask(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    return hex(mask)


def performance_mask(rows):
    fastest = max(r["efficiency"] for r in rows if r["group"] == 0)
    selected = {}
    for row in rows:
        if row["group"] == 0 and row["efficiency"] == fastest:
            selected.setdefault(row["core"], row["logical"])
    return hex(sum(1 << cpu for cpu in selected.values()))


if __name__ == "__main__":
    rows = core_sets()
    print(json.dumps(dict(sets=rows, highest_one_thread_mask=performance_mask(rows) if rows else None,
                          current_process_mask=affinity())))
