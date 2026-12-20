// Vulkan presentation: the window thread keeps its own copy of the current picture (so
// the GPU thread's display slot can be reused at once) and blits it, letterboxed, into a
// swapchain image at every present.
#include "gpu/vk_present.h"
#include "gpu/vk_device.h"
#include "platform.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace hotd3::gpu::vkp {
namespace {
using dev::u64;

#define VKCHECK(x)                                                                                  \
    do {                                                                                            \
        const VkResult r_ = (x);                                                                    \
        if (r_ != VK_SUCCESS) {                                                                     \
            std::fprintf(stderr, "[vkp] %s failed: %d (%s:%d)\n", #x, int(r_), __FILE__, __LINE__); \
            if (r_ == VK_ERROR_DEVICE_LOST) hotd3::gpu::dev::vk::device_lost();                     \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    int w = 0, h = 0;
    bool written = false;  // has had a picture copied in (until then its layout is undefined: not shown)
};
struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    size_t size = 0;
};

constexpr int kFrames = 2;
SDL_Window* g_window = nullptr;
bool g_active = false, g_block = true;
bool g_tear_ok = false;  // V-Sync is off: presents that can tear are allowed
VkDevice g_dev = VK_NULL_HANDLE;
VkSwapchainKHR g_sc = VK_NULL_HANDLE;
VkFormat g_sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
VkExtent2D g_sc_ext{};
std::vector<VkImage> g_sc_images;
std::vector<VkSemaphore> g_done_sem;  // per swapchain image: rendering finished
VkSemaphore g_acquire_sem[kFrames] = {};
VkCommandPool g_pool = VK_NULL_HANDLE;
VkCommandBuffer g_cb[kFrames] = {};
u64 g_cb_value[kFrames] = {};
int g_frame = 0;
u64 g_value = 0;  // presenter timeline: last value submitted
bool g_need_rebuild = false;
VkPresentModeKHR g_mode = VK_PRESENT_MODE_FIFO_KHR;

Img g_pic, g_ram;  // current picture (from the GPU), guest RAM picture
bool g_show_ram = true;
Buf g_staging[kFrames];  // guest RAM uploads
Buf g_readback;
Buf g_overlay[kFrames];  // overlay colour strips
Buf g_overlay_img[kFrames];  // overlay images (custom crosshairs)
Buf g_shot;              // HOTD3_WINDOW_SHOT readback
// Netplay stream: the picture scaled down on the GPU inside each present's own submission, read
// back a present later (nothing waits for it). Two slots, used in turn.
struct StreamSlot { Img img; Buf buf; u64 value = 0; bool full = false; int w = 0, h = 0; };
StreamSlot g_stream[2];
int g_stream_next = 0;
int g_stream_want_w = 0, g_stream_want_h = 0;
std::string g_shot_path;  // a capture's window shot, waiting for the next present
bool g_sc_readable = false;

// Pending for the next present: copy a device texture into g_pic.
struct Take { dev::Tex t; int w = 0, h = 0; dev::Sync ready = 0; bool on = false; } g_take;
bool g_ram_pending = false;
int g_ram_w = 0, g_ram_h = 0;

void destroy_img(Img& i) {
    if (i.img) vkDestroyImage(g_dev, i.img, nullptr);
    if (i.mem) vkFreeMemory(g_dev, i.mem, nullptr);
    i = Img{};
}
Img make_img(int w, int h) {
    Img i;
    i.w = w;
    i.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_B8G8R8A8_UNORM;
    ci.extent = {uint32_t(w), uint32_t(h), 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VKCHECK(vkCreateImage(g_dev, &ci, nullptr, &i.img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(g_dev, i.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKCHECK(vkAllocateMemory(g_dev, &ai, nullptr, &i.mem));
    VKCHECK(vkBindImageMemory(g_dev, i.img, i.mem, 0));
    return i;
}
Buf make_buf(size_t size, VkBufferUsageFlags usage) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    VKCHECK(vkCreateBuffer(g_dev, &ci, nullptr, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = UINT32_MAX;
    // (One the GPU writes and the CPU reads -- the pause screen's picture, the netplay stream's: memory the CPU caches,
    // where there is such. Uncached, reading back a 5120x2880 picture took ~400 ms -- Harry: "pressing the Pause key
    // has a delay before showing the menu", "present 419.0 ms" in his log.)
    if (usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX)
        ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VKCHECK(vkAllocateMemory(g_dev, &ai, nullptr, &b.mem));
    VKCHECK(vkBindBufferMemory(g_dev, b.buf, b.mem, 0));
    VKCHECK(vkMapMemory(g_dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}
void destroy_buf(Buf& b) {
    if (b.buf) vkDestroyBuffer(g_dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(g_dev, b.mem, nullptr);
    b = Buf{};
}

// Everything submitted to the queue is done. (Not vkDeviceWaitIdle: that needs every queue
// externally synchronised, but the GPU thread submits whenever it likes; it takes the queue
// mutex for each submission, so holding that makes this wait valid.)
void queue_idle() {
    auto& c = dev::vk::ctx();
    std::lock_guard lk(c.queue_m);
    vkQueueWaitIdle(c.queue);
}

void wait_presenter(u64 v) {
    if (!v) return;
    VkSemaphore s = dev::vk::presenter_timeline();
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s;
    wi.pValues = &v;
    vkWaitSemaphores(g_dev, &wi, 5000000000ull);
}

void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}
void global_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

void destroy_swapchain() {
    for (VkSemaphore s : g_done_sem) vkDestroySemaphore(g_dev, s, nullptr);
    g_done_sem.clear();
    g_sc_images.clear();
    if (g_sc) vkDestroySwapchainKHR(g_dev, g_sc, nullptr);
    g_sc = VK_NULL_HANDLE;
}

bool build_swapchain() {
    auto& c = dev::vk::ctx();
    queue_idle();
    VkSwapchainKHR old = g_sc;
    for (VkSemaphore s : g_done_sem) vkDestroySemaphore(g_dev, s, nullptr);
    g_done_sem.clear();
    VkSurfaceCapabilitiesKHR caps;
    VKCHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c.phys, c.surface, &caps));
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    if (caps.currentExtent.width != UINT32_MAX) {
        g_sc_ext = caps.currentExtent;
    } else {
        g_sc_ext = {uint32_t(std::clamp(w, int(caps.minImageExtent.width), int(caps.maxImageExtent.width))),
                    uint32_t(std::clamp(h, int(caps.minImageExtent.height), int(caps.maxImageExtent.height)))};
    }
    if (!g_sc_ext.width || !g_sc_ext.height) return false;  // minimised
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.phys, c.surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.phys, c.surface, &n, fmts.data());
    VkSurfaceFormatKHR fmt = fmts.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : fmts[0];
    for (const auto& f : fmts)  // UNORM like the GL window (no sRGB conversion of the picture)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            fmt = f;
            break;
        }
    g_sc_fmt = fmt.format;
    g_sc_readable = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.phys, c.surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.phys, c.surface, &n, modes.data());
    g_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!g_block) {
        for (VkPresentModeKHR m : modes)
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) g_mode = m;
        // No mailbox (AMD on Windows): immediate presents only with V-Sync off. With it on they tore wherever
        // Windows shows the borderless window without its compositor -- "tearing in the lower third" with
        // V-Sync on, issue #1 -- so the presents wait for the refresh there (FIFO).
        if (g_mode == VK_PRESENT_MODE_FIFO_KHR && g_tear_ok)
            for (VkPresentModeKHR m : modes)
                if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) g_mode = m;
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = c.surface;
    ci.minImageCount = std::max(caps.minImageCount, 3u);
#ifdef _WIN32
    // Windows, vsync (FIFO): two images, so at most one finished frame waits for the display.
    // With three, the driver queued two frames ahead (presents go through the desktop compositor
    // there): about two refreshes of extra aim lag and an uneven present rhythm (choppy).
    if (g_mode == VK_PRESENT_MODE_FIFO_KHR) ci.minImageCount = std::max(caps.minImageCount, 2u);
#endif
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = g_sc_ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                    (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);  // window shots
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                                                                        : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = g_mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = old;
#ifdef _WIN32
    // HOTD3_FULLSCREEN_MODE=exclusive in fullscreen: the display to this swapchain alone (VK_EXT_full_screen_exclusive,
    // application-controlled; acquired below). (The structs of vulkan_win32.h, which volk is built without.)
    struct FseInfo { VkStructureType sType; void* pNext; int mode; };
    struct FseWin32 { VkStructureType sType; const void* pNext; void* hmonitor; };
    static const bool fse_wanted = [] {
        const char* a = std::getenv("HOTD3_FULLSCREEN_MODE");
        return a && !std::strcmp(a, "exclusive");
    }();
    FseWin32 fw{VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_WIN32_INFO_EXT, nullptr, nullptr};
    FseInfo fi{VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT, &fw, 3 /* APPLICATION_CONTROLLED */};
    const bool fse = fse_wanted && c.fse && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN);
    if (fse) {
        fw.hmonitor = platform::monitor_of(
            SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
        ci.pNext = &fi;
    } else if (fse_wanted && !c.fse) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "[present] exclusive fullscreen: the Vulkan driver lacks VK_EXT_full_screen_exclusive\n");
        said = true;
    }
    // AMD on Windows: the driver may not take the display for itself on its own accord (its default for a
    // borderless window that covers the screen); the pictures go through the desktop compositor. Issue #19: a
    // Radeon 890M at 180 Hz went black with the whole desktop unreachable on every version after 1.0.0 -- the
    // presents wait for the refresh since (FIFO, issue #1), in the driver's own exclusive mode there. Composed,
    // a stuck present leaves the desktop, Alt-Tab and the Task Manager working. (Not tested on that hardware:
    // HOTD3_FULLSCREEN_MODE=default gives the driver's choice back, =composed asks for this on any GPU.)
    static const int composed_mode = [] {
        const char* a = std::getenv("HOTD3_FULLSCREEN_MODE");
        return a && !std::strcmp(a, "default") ? 0 : a && !std::strcmp(a, "composed") ? 2 : 1;
    }();
    FseInfo fd{VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT, nullptr, 2 /* DISALLOWED */};
    if (!fse && !fse_wanted && c.fse && (composed_mode == 2 || (composed_mode == 1 && c.props.vendorID == 0x1002))) {
        ci.pNext = &fd;
        static bool said = false;
        if (!said) std::fprintf(stderr, "[present] the driver's own exclusive fullscreen is not allowed (pictures through the desktop compositor)\n");
        said = true;
    }
#endif
    VKCHECK(vkCreateSwapchainKHR(g_dev, &ci, nullptr, &g_sc));
    if (old) vkDestroySwapchainKHR(g_dev, old, nullptr);
#ifdef _WIN32
    if (fse) {
        using AcquireFn = VkResult(VKAPI_PTR*)(VkDevice, VkSwapchainKHR);
        const auto acquire = reinterpret_cast<AcquireFn>(vkGetDeviceProcAddr(g_dev, "vkAcquireFullScreenExclusiveModeEXT"));
        const VkResult fr = acquire ? acquire(g_dev, g_sc) : VK_ERROR_EXTENSION_NOT_PRESENT;
        std::fprintf(stderr, "[present] exclusive fullscreen (VK_EXT_full_screen_exclusive): %s (%d)\n",
                     fr == VK_SUCCESS ? "acquired" : "refused", int(fr));
    }
#endif
    vkGetSwapchainImagesKHR(g_dev, g_sc, &n, nullptr);
    g_sc_images.resize(n);
    vkGetSwapchainImagesKHR(g_dev, g_sc, &n, g_sc_images.data());
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    g_done_sem.resize(n);
    for (auto& s : g_done_sem) VKCHECK(vkCreateSemaphore(g_dev, &si, nullptr, &s));
    std::fprintf(stderr, "[present] Vulkan swapchain %ux%u, %u images, %s\n", g_sc_ext.width, g_sc_ext.height, n,
                 g_mode == VK_PRESENT_MODE_FIFO_KHR ? "vsync (FIFO)" : g_mode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : "immediate");
    g_need_rebuild = false;
    return true;
}
}  // namespace

bool init(SDL_Window* window) {
    auto& c = dev::vk::ctx();
    if (!dev::vk::init(window) || !c.surface || !c.swapchain) return false;
    g_window = window;
    g_dev = c.device;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = c.queue_family;
    VKCHECK(vkCreateCommandPool(g_dev, &pci, nullptr, &g_pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = g_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kFrames;
    VKCHECK(vkAllocateCommandBuffers(g_dev, &ai, g_cb));
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& s : g_acquire_sem) VKCHECK(vkCreateSemaphore(g_dev, &si, nullptr, &s));
    for (auto& b : g_staging) b = make_buf(640 * 480 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    g_ram = make_img(640, 480);
    g_show_ram = true;
    if (!build_swapchain()) g_need_rebuild = true;
    g_active = true;
    return true;
}

bool active() { return g_active; }

// Windows: after a fullscreen switch the presentation stayed jumpy until a restart (the swapchain was
// rebuilt on the same surface, handed the old one: the driver kept how it had been showing that
// surface's frames -- through the compositor or straight to the display -- for the other mode). A
// fresh surface and a swapchain built without the old one is what a restart does.
void reset_surface() {
    if (!g_active) return;
    auto& c = dev::vk::ctx();
    queue_idle();
    destroy_swapchain();
    if (c.surface) vkDestroySurfaceKHR(c.instance, c.surface, nullptr);
    c.surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(g_window, c.instance, nullptr, &c.surface)) {
        std::fprintf(stderr, "[present] Vulkan surface: %s\n", SDL_GetError());
        return;
    }
    VkBool32 ok = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(c.phys, c.queue_family, c.surface, &ok);
    if (!ok) std::fprintf(stderr, "[present] the new Vulkan surface can't be presented to\n");
    g_need_rebuild = true;
    std::fprintf(stderr, "[present] Vulkan surface recreated\n");
}

void set_vsync(bool block, bool tear_ok) {
    if (block == g_block && tear_ok == g_tear_ok) return;
    g_block = block;
    g_tear_ok = tear_ok;
    g_need_rebuild = true;
}

dev::Sync take_texture(dev::Tex t, int w, int h, dev::Sync ready) {
    g_take = {t, w, h, ready, true};
    g_show_ram = false;
    return dev::Sync((g_value + 1) | dev::vk::kPresenterBit);  // the next present's submission
}

void take_ram(const void* bgra, int w, int h) {
    wait_presenter(g_cb_value[g_frame]);  // the staging buffer's last upload is done
    // (Any size: the pause menu's dimmed copy of the picture is the picture's own size, not guest RAM's 640x480.)
    if (g_staging[g_frame].size < size_t(w) * size_t(h) * 4) {
        destroy_buf(g_staging[g_frame]);
        g_staging[g_frame] = make_buf(size_t(w) * size_t(h) * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }
    std::memcpy(g_staging[g_frame].map, bgra, size_t(w) * size_t(h) * 4);
    g_ram_pending = true;
    g_ram_w = w;
    g_ram_h = h;
    g_show_ram = true;
}

// Copies a picture the GPU thread handed over (take_texture) and signals the presenter
// timeline value promised for it, without a swapchain image: used when a present can't
// happen (swapchain being rebuilt, window minimised). The GPU thread waits for that value
// before reusing the display slot, so it must always come.
void submit_without_present() {
    if (!g_take.on && !g_ram_pending) return;
    const int f = g_frame;
    wait_presenter(g_cb_value[f]);
    VkCommandBuffer cb = g_cb[f];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);
    std::vector<VkSemaphoreSubmitInfo> waits;
    if (g_ram_pending) {
        if (!g_ram.img || g_ram.w != g_ram_w || g_ram.h != g_ram_h) {
            queue_idle();
            destroy_img(g_ram);
            g_ram = make_img(g_ram_w, g_ram_h);
        }
        barrier(cb, g_ram.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        g_ram.written = true;
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(g_ram_w), uint32_t(g_ram_h), 1};
        vkCmdCopyBufferToImage(cb, g_staging[f].buf, g_ram.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        g_ram_pending = false;
    }
    if (g_take.on) {
        if (!g_pic.img || g_pic.w != g_take.w || g_pic.h != g_take.h) {
            queue_idle();
            destroy_img(g_pic);
            g_pic = make_img(g_take.w, g_take.h);
        }
        barrier(cb, g_pic.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        g_pic.written = true;
        VkImageCopy c{};
        c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.extent = {uint32_t(g_take.w), uint32_t(g_take.h), 1};
        vkCmdCopyImage(cb, dev::vk::image_of(g_take.t), VK_IMAGE_LAYOUT_GENERAL, g_pic.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        if (g_take.ready && !(g_take.ready & dev::vk::kPresenterBit)) {
            VkSemaphoreSubmitInfo gw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            gw.semaphore = dev::vk::gpu_timeline();
            gw.value = g_take.ready;
            gw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            waits.push_back(gw);
        }
        g_take.on = false;
    }
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[f] = value;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = dev::vk::presenter_timeline();
    sig.value = value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = uint32_t(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    {
        auto& c = dev::vk::ctx();
        std::lock_guard lk(c.queue_m);
        VKCHECK(vkQueueSubmit2(c.queue, 1, &si, VK_NULL_HANDLE));
    }
    dev::vk::presenter_submitted(value);
    g_frame = (g_frame + 1) % kFrames;
}

void request_shot(const std::string& path) { g_shot_path = path; }

void present(float x, float y, float pw, float ph, const std::vector<dev::OverlayRect>& overlay,
             const std::vector<dev::OverlayImage>& images) {
    if (!g_active) return;
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(g_window, &ww, &wh);
    if (!g_sc || g_need_rebuild || int(g_sc_ext.width) != ww || int(g_sc_ext.height) != wh) {
        if (!build_swapchain()) return submit_without_present();
    }
    const int f = g_frame;
    wait_presenter(g_cb_value[f]);  // this frame's command buffer is free again
    uint32_t idx = 0;
    static const bool trace = std::getenv("HOTD3_TRACE_PRESENT") != nullptr;
    const Uint64 acq_t0 = trace ? SDL_GetTicksNS() : 0;
    VkResult r = vkAcquireNextImageKHR(g_dev, g_sc, 1000000000ull, g_acquire_sem[f], VK_NULL_HANDLE, &idx);
    // HOTD3_TRACE_PRESENT: waiting here for a swapchain image means the display hadn't yet shown the frame before
    // (FIFO, two images): it missed its refresh -- a repeated frame on screen that the game's own timing can't see.
    if (trace) {
        const double ms = double(SDL_GetTicksNS() - acq_t0) / 1e6;
        if (ms > 2.0) std::fprintf(stderr, "[pace] waited %.2f ms for a swapchain image (the display was a refresh behind)\n", ms);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        g_need_rebuild = true;
        return submit_without_present();
    }
    if (r == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) g_need_rebuild = true;  // (Alt-Tab: again when back)
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return submit_without_present();
    VkCommandBuffer cb = g_cb[f];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);  // after everything submitted before (the GPU thread's frame included)
    // New pictures into our own images.
    if (g_ram_pending) {
        if (!g_ram.img || g_ram.w != g_ram_w || g_ram.h != g_ram_h) {
            queue_idle();
            destroy_img(g_ram);
            g_ram = make_img(g_ram_w, g_ram_h);
        }
        barrier(cb, g_ram.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        g_ram.written = true;
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(g_ram_w), uint32_t(g_ram_h), 1};
        vkCmdCopyBufferToImage(cb, g_staging[f].buf, g_ram.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        g_ram_pending = false;
    }
    std::vector<VkSemaphoreSubmitInfo> waits;
    VkSemaphoreSubmitInfo aw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    aw.semaphore = g_acquire_sem[f];
    aw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    waits.push_back(aw);
    if (g_take.on) {
        if (!g_pic.img || g_pic.w != g_take.w || g_pic.h != g_take.h) {
            queue_idle();
            destroy_img(g_pic);
            g_pic = make_img(g_take.w, g_take.h);
        }
        barrier(cb, g_pic.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        g_pic.written = true;
        VkImageCopy c{};
        c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.extent = {uint32_t(g_take.w), uint32_t(g_take.h), 1};
        vkCmdCopyImage(cb, dev::vk::image_of(g_take.t), VK_IMAGE_LAYOUT_GENERAL, g_pic.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        if (g_take.ready && !(g_take.ready & dev::vk::kPresenterBit)) {
            VkSemaphoreSubmitInfo gw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            gw.semaphore = dev::vk::gpu_timeline();
            gw.value = g_take.ready;
            gw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            waits.push_back(gw);
        }
        g_take.on = false;
    }
    global_barrier(cb);
    // Into the swapchain image: black, then the picture letterboxed.
    VkImage sc = g_sc_images[idx];
    barrier(cb, sc, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue black{};
    black.float32[3] = 1.0f;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    const Img& src = g_show_ram ? g_ram : g_pic;
    if (src.img && src.written) {
        global_barrier(cb);
        VkImageBlit b{};
        b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b.srcOffsets[1] = {src.w, src.h, 1};
        b.dstOffsets[0] = {int(x), int(y), 0};
        b.dstOffsets[1] = {int(x + pw), int(y + ph), 1};
        // Scale Filtering (HOTD3_SCALE_FILTER): linear, or point sampling (nearest).
        static const bool point = std::getenv("HOTD3_SCALE_FILTER") && !std::strcmp(std::getenv("HOTD3_SCALE_FILTER"), "point");
        vkCmdBlitImage(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b,
                       point ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    }
    StreamSlot* stream = nullptr;
    if (src.img && src.written && g_stream_want_w > 0 && g_stream_want_h > 0) {
        StreamSlot& st = g_stream[g_stream_next];
        wait_presenter(st.value);  // (two presents ago: long done)
        if (st.w != g_stream_want_w || st.h != g_stream_want_h || !st.img.img) {
            destroy_img(st.img);
            destroy_buf(st.buf);
            st.w = g_stream_want_w;
            st.h = g_stream_want_h;
            st.img = make_img(st.w, st.h);
            st.buf = make_buf(size_t(st.w) * size_t(st.h) * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        barrier(cb, st.img.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit b{};
        b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b.srcOffsets[1] = {src.w, src.h, 1};
        b.dstOffsets[1] = {st.w, st.h, 1};
        vkCmdBlitImage(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, st.img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_LINEAR);
        barrier(cb, st.img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(st.w), uint32_t(st.h), 1};
        vkCmdCopyImageToBuffer(cb, st.img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st.buf.buf, 1, &c);
        stream = &st;
        g_stream_next ^= 1;
    }
    // Overlay (crosshairs, Sinden border): each rectangle copied from a strip of its colour,
    // as many rows at a time as the strip holds.
    if (!overlay.empty()) {
        global_barrier(cb);
        constexpr uint32_t kPx = 16384;  // pixels per colour strip (>= any window width)
        const size_t need = overlay.size() * kPx * 4;
        if (g_overlay[f].size < need) {
            destroy_buf(g_overlay[f]);
            g_overlay[f] = make_buf(need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        auto* px = static_cast<uint32_t*>(g_overlay[f].map);
        std::vector<VkBufferImageCopy> regions;
        for (size_t i = 0; i < overlay.size(); ++i) {
            const dev::OverlayRect& r = overlay[i];
            const int x0 = std::max(0, r.x), y0 = std::max(0, r.y);
            const int x1 = std::min(int(g_sc_ext.width), r.x + r.w), y1 = std::min(int(g_sc_ext.height), r.y + r.h);
            if (x1 <= x0 || y1 <= y0 || uint32_t(x1 - x0) > kPx) continue;
            const uint32_t c = rgba ? (0xFF000000u | uint32_t(r.b) << 16 | uint32_t(r.g) << 8 | r.r)
                                    : (0xFF000000u | uint32_t(r.r) << 16 | uint32_t(r.g) << 8 | r.b);
            std::fill_n(px + i * kPx, kPx, c);
            const int rows = int(kPx / uint32_t(x1 - x0));
            for (int yy = y0; yy < y1; yy += rows) {
                VkBufferImageCopy rc{};
                rc.bufferOffset = i * kPx * 4;
                rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                rc.imageOffset = {x0, yy, 0};
                rc.imageExtent = {uint32_t(x1 - x0), uint32_t(std::min(rows, y1 - yy)), 1};
                regions.push_back(rc);
            }
        }
        if (!regions.empty())
            vkCmdCopyBufferToImage(cb, g_overlay[f].buf, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()),
                                   regions.data());
    }
    // Custom crosshair images: their pixels in a buffer, each run of drawn pixels in a row copied
    // into the window (no blending in this copy-only path: see crosshair_image.h).
    if (!images.empty()) {
        global_barrier(cb);
        size_t need = 0;
        for (const auto& im : images) need += size_t(im.w) * size_t(im.h) * 4;
        if (g_overlay_img[f].size < need) {
            destroy_buf(g_overlay_img[f]);
            g_overlay_img[f] = make_buf(need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        auto* px = static_cast<uint32_t*>(g_overlay_img[f].map);
        std::vector<VkBufferImageCopy> regions;
        size_t base = 0;
        const int sw = int(g_sc_ext.width), sh = int(g_sc_ext.height);
        for (const auto& im : images) {
            const size_t n = size_t(im.w) * size_t(im.h);
            for (size_t i = 0; i < n; ++i) {
                const uint32_t c = im.px[i];  // 0xAARRGGBB = B,G,R,A bytes (BGRA swapchains)
                px[base + i] = rgba ? ((c & 0xFF00FF00u) | (c & 0xFFu) << 16 | (c >> 16 & 0xFFu)) : c;
            }
            for (int row = 0; row < im.h; ++row) {
                const int wy = im.y + row;
                if (wy < 0 || wy >= sh) continue;
                const uint32_t* line = im.px + size_t(row) * size_t(im.w);
                for (int x0 = 0; x0 < im.w;) {
                    if (!(line[x0] >> 24)) { ++x0; continue; }
                    int x1 = x0;
                    while (x1 < im.w && (line[x1] >> 24)) ++x1;
                    const int a = std::max(x0, -im.x), b = std::min(x1, sw - im.x);  // clip to the window
                    if (b > a) {
                        VkBufferImageCopy rc{};
                        rc.bufferOffset = (base + size_t(row) * size_t(im.w) + size_t(a)) * 4;
                        rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        rc.imageOffset = {im.x + a, wy, 0};
                        rc.imageExtent = {uint32_t(b - a), 1, 1};
                        regions.push_back(rc);
                    }
                    x0 = x1;
                }
            }
            base += n;
        }
        if (!regions.empty())
            vkCmdCopyBufferToImage(cb, g_overlay_img[f].buf, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()),
                                   regions.data());
    }
    // HOTD3_WINDOW_SHOT=N (testing): what the window shows at the N-th present, to
    // work/window_shot.ppm (the GL path's equivalent counts guest vblanks).
    static const long shot_at = [] {
        const char* e = std::getenv("HOTD3_WINDOW_SHOT");
        return e && !std::strchr(e, ':') ? std::atol(e) : -1;
    }();
    static long presents = 0;
    const bool shot = ((shot_at >= 0 && presents++ == shot_at) || !g_shot_path.empty()) && g_sc_readable;
    const std::string shot_path = g_shot_path.empty() ? "work/window_shot.ppm" : g_shot_path;
    g_shot_path.clear();
    if (shot) {
        destroy_buf(g_shot);
        g_shot = make_buf(size_t(g_sc_ext.width) * g_sc_ext.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy rc{};
        rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rc.imageExtent = {g_sc_ext.width, g_sc_ext.height, 1};
        vkCmdCopyImageToBuffer(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_shot.buf, 1, &rc);
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[f] = value;
    if (stream) { stream->value = value; stream->full = true; }
    VkSemaphoreSubmitInfo sig[2]{};
    sig[0].sType = sig[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig[0].semaphore = g_done_sem[idx];
    sig[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    sig[1].semaphore = dev::vk::presenter_timeline();
    sig[1].value = value;
    sig[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = uint32_t(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 2;
    si.pSignalSemaphoreInfos = sig;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &g_done_sem[idx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_sc;
    pi.pImageIndices = &idx;
    {
        auto& c = dev::vk::ctx();
        std::lock_guard lk(c.queue_m);
        VKCHECK(vkQueueSubmit2(c.queue, 1, &si, VK_NULL_HANDLE));
        r = vkQueuePresentKHR(c.queue, &pi);
    }
    dev::vk::presenter_submitted(value);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) g_need_rebuild = true;
    g_frame = (g_frame + 1) % kFrames;
    if (shot) {
        wait_presenter(value);
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        const auto* p = static_cast<const uint8_t*>(g_shot.map);
        if (std::FILE* fp = std::fopen(shot_path.c_str(), "wb")) {
            std::fprintf(fp, "P6\n%u %u\n255\n", g_sc_ext.width, g_sc_ext.height);
            for (size_t i = 0; i < size_t(g_sc_ext.width) * g_sc_ext.height; ++i) {
                const uint8_t rgb[3] = {p[i * 4 + (rgba ? 0 : 2)], p[i * 4 + 1], p[i * 4 + (rgba ? 2 : 0)]};
                std::fwrite(rgb, 1, 3, fp);
            }
            std::fclose(fp);
        }
        std::fprintf(stderr, "[present] wrote %s (%ux%u, Vulkan)\n", shot_path.c_str(), g_sc_ext.width, g_sc_ext.height);
    }
}

bool read_picture(std::vector<uint8_t>& bgra, int& w, int& h) {
    const Img& src = g_show_ram ? g_ram : g_pic;
    if (!src.img || !src.written) return false;
    w = src.w;
    h = src.h;
    const size_t bytes = size_t(w) * size_t(h) * 4;
    if (g_readback.size < bytes) {
        destroy_buf(g_readback);
        g_readback = make_buf(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
    queue_idle();
    VkCommandBuffer cb = g_cb[g_frame];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {uint32_t(w), uint32_t(h), 1};
    vkCmdCopyImageToBuffer(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, g_readback.buf, 1, &c);
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[g_frame] = value;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = dev::vk::presenter_timeline();
    sig.value = value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    {
        auto& ctx = dev::vk::ctx();
        std::lock_guard lk(ctx.queue_m);
        VKCHECK(vkQueueSubmit2(ctx.queue, 1, &si, VK_NULL_HANDLE));
    }
    dev::vk::presenter_submitted(value);
    wait_presenter(value);
    bgra.resize(bytes);
    std::memcpy(bgra.data(), g_readback.map, bytes);
    return true;
}


void stream_request(int w, int h) {
    g_stream_want_w = w;
    g_stream_want_h = h;
}

bool stream_take(std::vector<uint8_t>& bgra, int& w, int& h) {
    // The older recorded slot first (the one the next present records into), if its copy is done.
    for (int k = 0; k < 2; ++k) {
        StreamSlot& st = g_stream[(g_stream_next + k) & 1];
        if (!st.full) continue;
        uint64_t done = 0;
        if (vkGetSemaphoreCounterValue(g_dev, dev::vk::presenter_timeline(), &done) != VK_SUCCESS || done < st.value) return false;
        st.full = false;
        w = st.w;
        h = st.h;
        bgra.resize(size_t(w) * size_t(h) * 4);
        std::memcpy(bgra.data(), st.buf.map, bgra.size());
        return true;
    }
    return false;
}

void shutdown() {
    if (!g_active) return;
    queue_idle();
    destroy_swapchain();
    destroy_img(g_pic);
    destroy_img(g_ram);
    for (auto& b : g_staging) destroy_buf(b);
    destroy_buf(g_readback);
    for (auto& b : g_overlay) destroy_buf(b);
    for (auto& b : g_overlay_img) destroy_buf(b);
    destroy_buf(g_shot);
    for (auto& st : g_stream) { destroy_img(st.img); destroy_buf(st.buf); }
    g_active = false;
}

}  // namespace hotd3::gpu::vkp
