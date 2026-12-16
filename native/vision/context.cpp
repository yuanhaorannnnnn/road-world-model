#include "context.h"

#include <fstream>
#include <sstream>

namespace rw {
namespace {
void egl(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string(what) + " - EGL error " + std::to_string(eglGetError()));
}

GLuint compile(GLenum type, const std::string &file) {
    std::ifstream input(file);
    require(input.good(), "Missing shader " + file);
    std::ostringstream text;
    text << input.rdbuf();
    auto code = text.str();
    const char *str = code.c_str();
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &str, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        glDeleteShader(shader);
        throw std::runtime_error(file + " - " + log);
    }
    return shader;
}
} // namespace

void checkGL(const char *op) {
    auto err = glGetError();
    if (err != GL_NO_ERROR)
        throw std::runtime_error(std::string(op) + " - GL error " + std::to_string(err));
}

Context::Context(const std::string &shaders) : folder(shaders) {
    RW(cudaGetDevice(&device));
    RW(cudaDriverGetVersion(&driver));
    cudaDeviceProp props{};
    RW(cudaGetDeviceProperties(&props, device));
    gpu = props.name;
    major = props.major;
    minor = props.minor;
    auto query = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    auto platform =
        reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    auto attr =
        reinterpret_cast<PFNEGLQUERYDEVICEATTRIBEXTPROC>(eglGetProcAddress("eglQueryDeviceAttribEXT"));
    require(query && platform && attr, "EGL device enumeration unavailable");
    EGLDeviceEXT devices[64];
    EGLint count = 0;
    egl(query(64, devices, &count), "enumerate graphics devices");
    for (int j = 0; j < count; ++j) {
        EGLAttrib ordinal = -1;
        if (!attr(devices[j], EGL_CUDA_DEVICE_NV, &ordinal)) continue;
        display = platform(EGL_PLATFORM_DEVICE_EXT, devices[j], nullptr);
        if (!display || !eglInitialize(display, nullptr, nullptr)) continue;
        const EGLint cfg_attrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE,
                                    EGL_OPENGL_BIT, EGL_NONE};
        EGLConfig config = nullptr;
        EGLint n = 0;
        if (!eglChooseConfig(display, cfg_attrs, &config, 1, &n) || n != 1) continue;
        const EGLint ctx_attrs[] = {EGL_CONTEXT_MAJOR_VERSION,
                                    4,
                                    EGL_CONTEXT_MINOR_VERSION,
                                    5,
                                    EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                    EGL_NONE};
        const auto api = eglQueryAPI();
        egl(eglBindAPI(EGL_OPENGL_API), "bind desktop GL");
        context = eglCreateContext(display, config, EGL_NO_CONTEXT, ctx_attrs);
        eglBindAPI(api);
        if (!context) continue;
        try {
            bind();
            int ids[64];
            unsigned int available = 0;
            cudaError_t state = cudaGLGetDevices(&available, ids, 64, cudaGLDeviceListAll);
            if (state == cudaSuccess && std::find(ids, ids + available, device) != ids + available) {
                renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
                version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
                glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
                glDisable(GL_DITHER);
                GLint extensions = 0;
                glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
                for (int idx = 0; idx < extensions; ++idx) {
                    auto ext = reinterpret_cast<const char *>(glGetStringi(GL_EXTENSIONS, idx));
                    if (std::string(ext) == "GL_ARB_sample_locations") {
                        samples = reinterpret_cast<PFNGLNAMEDFRAMEBUFFERSAMPLELOCATIONSFVARBPROC>(
                            eglGetProcAddress("glNamedFramebufferSampleLocationsfvARB"));
                    }
                }
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                glPixelStorei(GL_PACK_ALIGNMENT, 1);
                checkGL("bind GPU camera");
                release();
                return;
            }
            if (state != cudaSuccess) cudaGetLastError();
            release();
        } catch (...) {
            if (active) {
                eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
                active = false;
            }
            eglDestroyContext(display, context);
            throw;
        }
        eglDestroyContext(display, context);
        context = EGL_NO_CONTEXT;
    }
    throw std::runtime_error("No EGL OpenGL 4.5 hardware context on selected CUDA device");
}

void Context::bind() {
    require(!active, "Nested GPU draw");
    RW(cudaGetDevice(&previous_cuda));
    if (previous_cuda != device) RW(cudaSetDevice(device));
    previous_display = eglGetCurrentDisplay();
    previous = eglGetCurrentContext();
    draw = eglGetCurrentSurface(EGL_DRAW);
    read = eglGetCurrentSurface(EGL_READ);
    if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) {
        if (previous_cuda != device) cudaSetDevice(previous_cuda);
        egl(false, "enter off-screen camera");
    }
    active = true;
}

void Context::release() {
    require(active, "Inactive GPU context");
    bool ok = previous ? eglMakeCurrent(previous_display, draw, read, previous)
                       : eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    active = false;
    if (previous_cuda != device) RW(cudaSetDevice(previous_cuda));
    egl(ok, "release off-screen camera");
}

Context::~Context() {
    if (context != EGL_NO_CONTEXT) {
        if (active) eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(display, context);
        // A display can be shared with other GL clients in this process.
    }
}

Program::Program(const std::string &folder, const char *vertex, const char *fragment) {
    id_ = glCreateProgram();
    try {
        for (const char *name : {vertex, fragment}) {
            GLuint stage =
                compile(name == vertex ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER, folder + "/" + name);
            glAttachShader(id_, stage);
            glDeleteShader(stage);
        }
        glLinkProgram(id_);
        GLint ok = 0;
        glGetProgramiv(id_, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096] = {};
            glGetProgramInfoLog(id_, sizeof(log), nullptr, log);
            throw std::runtime_error(std::string(fragment) + " - " + log);
        }
    } catch (...) {
        glDeleteProgram(id_);
        throw;
    }
}

void Program::camera(const Lens &l, bool sky) const {
    float rotation[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rotation[3 * i + j] = static_cast<float>(l.pose[4 * i + j]);
    glUniformMatrix3fv(0, 1, GL_FALSE, rotation); // camera_from_world
    if (!sky) glUniform3f(3, l.pose[3], l.pose[7], l.pose[11]);
    glUniform4f(4, 2 * l.fx / l.w, 2 * l.fy / l.h, 2 * l.cx / l.w - 1, 2 * l.cy / l.h - 1);
}

void Target::destroy() {
    if (resource_) cudaGraphicsUnregisterResource(resource_);
    resource_ = nullptr;
    if (pbo_) glDeleteBuffers(1, &pbo_);
    if (framebuffer_) glDeleteFramebuffers(1, &framebuffer_);
    if (depth_) glDeleteTextures(1, &depth_);
    if (colour_) glDeleteTextures(1, &colour_);
    pbo_ = framebuffer_ = depth_ = colour_ = 0;
    w_ = h_ = 0;
}
Target::~Target() { destroy(); }

void Target::start(int width, int height, bool share,
                   PFNGLNAMEDFRAMEBUFFERSAMPLELOCATIONSFVARBPROC samples) {
    if (w_ != width || h_ != height) {
        destroy();
        glCreateFramebuffers(1, &framebuffer_);
        GLenum target = samples ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
        glCreateTextures(target, 1, &colour_);
        if (samples)
            glTextureStorage2DMultisample(colour_, 4, GL_RGBA32F, width, height, GL_FALSE);
        else
            glTextureStorage2D(colour_, 1, GL_RGBA32F, width, height);
        glNamedFramebufferTexture(framebuffer_, GL_COLOR_ATTACHMENT0, colour_, 0);
        glCreateTextures(target, 1, &depth_);
        if (samples)
            glTextureStorage2DMultisample(depth_, 4, GL_DEPTH_COMPONENT32F, width, height, GL_FALSE);
        else
            glTextureStorage2D(depth_, 1, GL_DEPTH_COMPONENT32F, width, height);
        glNamedFramebufferTexture(framebuffer_, GL_DEPTH_ATTACHMENT, depth_, 0);
        require(glCheckNamedFramebufferStatus(framebuffer_, GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
                "Incomplete optical framebuffer");
        if (samples) {
            // One centre ray for metric depth. Four colour samples with
            // centroid exactly at the calibrated pixel centre.
            constexpr GLfloat pattern[] = {.5f, .5f, .0625f, .375f, .8125f, .1875f, .625f, .9375f};
            samples(framebuffer_, 0, 4, pattern);
            glNamedFramebufferParameteri(framebuffer_, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB,
                                         GL_TRUE);
            glNamedFramebufferParameteri(framebuffer_, GL_FRAMEBUFFER_SAMPLE_LOCATION_PIXEL_GRID_ARB,
                                         GL_FALSE);
        } else {
            glTextureParameteri(colour_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTextureParameteri(colour_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTextureParameteri(colour_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTextureParameteri(colour_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        if (share) {
            glCreateBuffers(1, &pbo_);
            glNamedBufferStorage(pbo_, size_t(width) * height * sizeof(float4), nullptr, 0);
            checkGL("create optical framebuffer");
            RW(cudaGraphicsGLRegisterBuffer(&resource_, pbo_, cudaGraphicsRegisterFlagsReadOnly));
        }
        checkGL("create camera target");
        w_ = width;
        h_ = height;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
    glViewport(0, 0, w_, h_);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_GREATER);
    glClearColor(0, 0, 0, 0);
    glClearDepth(0.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

Mesh::Mesh(const float *v, int n, int stride, const int *f, int count) {
    require(n > 0 && count >= 0 && (stride == 7 || stride == 14), "Invalid vertex layout");
    require((count ? count : n) % 3 == 0, "Incomplete mesh");
    if (count) {
        auto bounds = std::minmax_element(f, f + count);
        require(*bounds.first >= 0 && *bounds.second < n, "Invalid draw index");
    }
    length = count ? count : n;
    bytes = size_t(n) * stride * 4 + size_t(count) * 4;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glNamedBufferStorage(vbo, size_t(n) * stride * 4, v, 0);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, stride * 4);
    auto attribute = [&](GLuint index, int size, GLuint offset) {
        glEnableVertexArrayAttrib(vao, index);
        glVertexArrayAttribFormat(vao, index, size, GL_FLOAT, GL_FALSE, offset * 4);
        glVertexArrayAttribBinding(vao, index, 0);
    };
    attribute(0, 3, 0);
    if (stride == 7) {
        attribute(1, 3, 3);
        attribute(2, 1, 6);
    } else {
        attribute(1, 2, 3);
        attribute(2, 3, 5);
        attribute(3, 3, 8);
        attribute(4, 3, 11);
    }
    if (count) {
        glCreateBuffers(1, &ebo);
        glNamedBufferStorage(ebo, size_t(count) * 4, f, 0);
        glVertexArrayElementBuffer(vao, ebo);
    }
    checkGL("upload model");
}
Mesh::~Mesh() {
    if (ebo) glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
}
void Mesh::draw() const {
    glBindVertexArray(vao);
    if (ebo)
        glDrawElements(GL_TRIANGLES, length, GL_UNSIGNED_INT, nullptr);
    else
        glDrawArrays(GL_TRIANGLES, 0, length);
}
} // namespace rw
