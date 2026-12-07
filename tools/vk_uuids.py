#!/usr/bin/env python3
"""List Vulkan physical devices with their UUIDs without creating any logical device.

``vulkaninfo --summary`` calls vkCreateDevice on every GPU; on a shared box one
full GPU (someone else's job) makes that fail and the whole listing aborts, so
the AgenticDriving launcher cannot map nvidia-smi indices to Vulkan adapters.
This prints the same lines the launcher parses (``GPU<n>:`` / ``deviceName`` /
``deviceUUID``) from vkGetPhysicalDeviceProperties2 alone, in the loader's
enumeration order (the order vulkaninfo and CARLA's -graphicsadapter use).
"""
import ctypes as C
import sys

VK_STYPE_APPLICATION_INFO = 0
VK_STYPE_INSTANCE_CREATE_INFO = 1
VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001
VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004


class AppInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("pApplicationName", C.c_char_p),
                ("applicationVersion", C.c_uint32), ("pEngineName", C.c_char_p),
                ("engineVersion", C.c_uint32), ("apiVersion", C.c_uint32)]


class InstanceInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("flags", C.c_uint32),
                ("pApplicationInfo", C.POINTER(AppInfo)), ("enabledLayerCount", C.c_uint32),
                ("ppEnabledLayerNames", C.c_void_p), ("enabledExtensionCount", C.c_uint32),
                ("ppEnabledExtensionNames", C.c_void_p)]


class IDProps(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("deviceUUID", C.c_ubyte * 16),
                ("driverUUID", C.c_ubyte * 16), ("deviceLUID", C.c_ubyte * 8),
                ("deviceNodeMask", C.c_uint32), ("deviceLUIDValid", C.c_uint32)]


class Props2(C.Structure):
    # VkPhysicalDeviceProperties is ~830 bytes; a generous raw buffer avoids spelling out VkPhysicalDeviceLimits.
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("properties", C.c_ubyte * 4096)]


def main() -> int:
    vk = C.CDLL("libvulkan.so.1")
    app = AppInfo(VK_STYPE_APPLICATION_INFO, None, b"vk_uuids", 1, b"none", 1, (1 << 22) | (1 << 12))  # API 1.1
    info = InstanceInfo(VK_STYPE_INSTANCE_CREATE_INFO, None, 0, C.pointer(app), 0, None, 0, None)
    inst = C.c_void_p()
    if vk.vkCreateInstance(C.byref(info), None, C.byref(inst)) != 0:
        print("vkCreateInstance failed", file=sys.stderr)
        return 1
    count = C.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, C.byref(count), None)
    devices = (C.c_void_p * count.value)()
    vk.vkEnumeratePhysicalDevices(inst, C.byref(count), devices)
    print("Devices:\n========")
    for i in range(count.value):
        ident = IDProps(VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES, None)
        props = Props2(VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2, C.cast(C.pointer(ident), C.c_void_p))
        vk.vkGetPhysicalDeviceProperties2(C.c_void_p(devices[i]), C.byref(props))
        raw = bytes(props.properties)
        name = raw[20:20 + 256].split(b"\0", 1)[0].decode(errors="replace")   # after 5 uint32 fields
        u = bytes(ident.deviceUUID).hex()
        print(f"GPU{i}:\n\tdeviceName         = {name}\n"
              f"\tdeviceUUID         = {u[:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:]}")
    vk.vkDestroyInstance(inst, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
