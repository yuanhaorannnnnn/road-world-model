#pragma once
#include "vision.h"

#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cuda_gl_interop.h>

#include <array>
#include <memory>

namespace rw {

void checkGL(const char *op);
struct Context {
    explicit Context(const std::string &shaders);
    ~Context();
    void bind();
    void release();
    std::string renderer, version, gpu;
    PFNGLNAMEDFRAMEBUFFERSAMPLELOCATIONSFVARBPROC samples = nullptr;
    std::string folder;
    int device = -1, driver = 0;
    int major = 0, minor = 0;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    EGLDisplay previous_display = EGL_NO_DISPLAY;
    EGLContext previous = EGL_NO_CONTEXT;
    EGLSurface draw = EGL_NO_SURFACE, read = EGL_NO_SURFACE;
    bool active = false;
    int previous_cuda = -1;
};

class Program {
  public:
    Program(const std::string &folder, const char *vertex, const char *fragment);
    ~Program() {
        if (id_) glDeleteProgram(id_);
    }
    Program(const Program &) = delete;
    GLuint id() const { return id_; }
    void use() const { glUseProgram(id_); }
    void camera(const Lens &lens, bool sky = false) const;

  private:
    GLuint id_ = 0;
};

// Reversed-Z optical framebuffer. Pixel (0,0) is the first row read by CUDA.
class Target {
  public:
    Target() = default;
    ~Target();
    Target(const Target &) = delete;
    void start(int width, int height, bool share = true,
               PFNGLNAMEDFRAMEBUFFERSAMPLELOCATIONSFVARBPROC samples = nullptr);
    template <typename Op> void process(cudaStream_t stream, Op op) {
        checkGL("off-screen draw");
        glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo_);
        glReadPixels(0, 0, w_, h_, GL_RGBA, GL_FLOAT, nullptr);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        checkGL("optical readback");
        RW(cudaGraphicsMapResources(1, &resource_, stream));
        try {
            float4 *pixels = nullptr;
            size_t n = 0;
            RW(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void **>(&pixels), &n, resource_));
            require(n == size_t(w_) * h_ * sizeof(float4), "Unexpected shared camera size");
            op(pixels);
        } catch (...) {
            cudaGraphicsUnmapResources(1, &resource_, stream);
            throw;
        }
        RW(cudaGraphicsUnmapResources(1, &resource_, stream));
    }
    GLuint colour() const { return colour_; }

  private:
    int w_ = 0, h_ = 0;
    GLuint framebuffer_ = 0, colour_ = 0, depth_ = 0, pbo_ = 0;
    cudaGraphicsResource_t resource_ = nullptr;
    void destroy();
};

// Vertex data remains immutable until explicitly replaced or the owner is evicted.
struct Mesh {
    Mesh(const float *vertices, int n, int stride, const int *indices, int count);
    ~Mesh();
    Mesh(const Mesh &) = delete;
    void draw() const;
    GLuint vao = 0, vbo = 0, ebo = 0;
    int length = 0;
    size_t bytes = 0;
};

struct Instance {
    Mesh *mesh;
    std::array<float, 16> transform;
    int slot;
};

struct Texture {
    Texture(int w, int h, const uint8_t *image, bool repeat);
    Texture(const Texture &) = delete;
    ~Texture() {
        if (id) glDeleteTextures(1, &id);
    }
    GLuint id = 0;
};

struct SunMap {
    SunMap();
    ~SunMap();
    void start();
    static constexpr int size = 2048;
    GLuint framebuffer = 0, depth = 0;
};

struct Draw {
    Mesh *mesh;
    std::array<float, 16> transform;
    GLuint diffuse, normal, rough, detail;
    float fade = 1.f, role = 0.f;
};

struct Environment {
    std::array<float, 3> sun;
    std::array<float, 2> centre;
    float span, half_width, sea_level;
    GLuint sky, noise;
    bool district, reflect;
    std::array<float, 3> far_chart{};
    std::array<float, 4> bands{};
    float model_cull = 0;
    int layer = 0;
};

struct Raster {
    explicit Raster(Context &ctx);
    void vehicles(Frame &frame, const std::vector<Actor> &actors, const std::vector<Instance> &objects);
    Context &context;
    Target main, mirror, coverage;
    Program vehicle, light, material, sky, resolve;
    SunMap sun[2];
    ~Raster();
    GLuint ownership = 0;
    int mask_width = 0, mask_height = 0;
    void shadows(const Environment &env, const std::vector<Draw> &objects);
    void colour(Frame &frame, const Environment &env, const std::vector<Draw> &objects);

  private:
    void pass(const Lens &lens, const Environment &env, const std::vector<Draw> &objects,
              bool reflection);
};

} // namespace rw
