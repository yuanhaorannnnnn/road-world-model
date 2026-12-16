#include "context.h"

#include <algorithm>

namespace rw {

Raster::Raster(Context &ctx)
    : context(ctx), vehicle(ctx.folder, "actor.vert.glsl", "actor.frag.glsl"),
      light(ctx.folder, "light.vert.glsl", "light.frag.glsl"),
      material(ctx.folder, "surface.vert.glsl", "surface.frag.glsl"),
      sky(ctx.folder, "sky.vert.glsl", "sky.frag.glsl"),
      resolve(ctx.folder, "resolve.vert.glsl", "resolve.frag.glsl") {}

void Raster::vehicles(Frame &frame, const std::vector<Actor> &actors,
                      const std::vector<Instance> &objects) {
    if (actors.empty()) {
        frame.composite(nullptr, actors);
        return;
    }
    main.start(frame.lens.w, frame.lens.h);
    vehicle.use();
    vehicle.camera(frame.lens);
    int slot = -1;
    for (auto &object : objects) {
        if (slot != object.slot) glUniform1i(9, slot = object.slot);
        glUniformMatrix4fv(5, 1, GL_TRUE, object.transform.data());
        object.mesh->draw();
    }
    main.process(frame.stream, [&](const float4 *pixels) { frame.composite(pixels, actors); });
}

Texture::Texture(int w, int h, const uint8_t *data, bool repeat) {
    require(w > 0 && h > 0 && w <= 4096 && h <= 4096, "Invalid material extent");
    glCreateTextures(GL_TEXTURE_2D, 1, &id);
    int levels = 1;
    for (int n = std::max(w, h); n > 1; n >>= 1) ++levels;
    glTextureStorage2D(id, levels, GL_RGBA8, w, h);
    glTextureSubImage2D(id, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameterf(id, GL_TEXTURE_MAX_ANISOTROPY, 4.f);
    glGenerateTextureMipmap(id);
    checkGL("upload surface texture");
}

SunMap::SunMap() {
    glCreateFramebuffers(1, &framebuffer);
    glCreateTextures(GL_TEXTURE_2D, 1, &depth);
    glTextureStorage2D(depth, 1, GL_DEPTH_COMPONENT32F, size, size);
    glTextureParameteri(depth, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depth, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depth, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(depth, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(depth, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTextureParameteri(depth, GL_TEXTURE_COMPARE_FUNC, GL_GEQUAL);
    glNamedFramebufferTexture(framebuffer, GL_DEPTH_ATTACHMENT, depth, 0);
    glNamedFramebufferDrawBuffer(framebuffer, GL_NONE);
    glNamedFramebufferReadBuffer(framebuffer, GL_NONE);
    require(glCheckNamedFramebufferStatus(framebuffer, GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
            "Incomplete illumination buffer");
}
SunMap::~SunMap() {
    glDeleteTextures(1, &depth);
    glDeleteFramebuffers(1, &framebuffer);
}
void SunMap::start() {
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glViewport(0, 0, size, size);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_GREATER);
    glDepthMask(GL_TRUE);
    glClearDepth(0.0);
    glClear(GL_DEPTH_BUFFER_BIT);
}

namespace {
void sunlight(const Environment &env) {
    glUniform3fv(9, 1, env.sun.data());
    if (env.layer)
        glUniform3fv(10, 1, env.far_chart.data());
    else
        glUniform3f(10, env.centre[0], env.centre[1], 1.f / env.span);
    bool cascades = env.far_chart[2] > 0;
    glUniform1f(14, cascades && env.sea_level > -1e5f ? env.sea_level : 0.f);
}
void draw(const std::vector<Draw> &objects, bool light) {
    GLuint bound[4] = {~0u, ~0u, ~0u, ~0u};
    bool capture = false;
    for (const auto &item : objects) {
        if (!light) {
            if (!capture && item.role == 2) {
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
                capture = true;
            }
            glUniform2f(15, item.fade, item.role);
        }
        glUniformMatrix4fv(5, 1, GL_TRUE, item.transform.data());
        GLuint handles[4] = {item.diffuse, item.normal, item.rough, item.detail};
        for (int i = 0; i < (light ? 1 : 4); ++i) {
            if (handles[i] == bound[i]) continue;
            glBindTextureUnit(i, handles[i]);
            bound[i] = handles[i];
        }
        item.mesh->draw();
    }
}
} // namespace

void Raster::shadows(const Environment &env, const std::vector<Draw> &objects) {
    sun[env.layer].start();
    light.use();
    sunlight(env);
    draw(objects, true);
    checkGL("cast shadows");
}

Raster::~Raster() {
    if (ownership) glDeleteTextures(1, &ownership);
}

void Raster::pass(const Lens &lens, const Environment &env, const std::vector<Draw> &objects,
                  bool reflection) {
    // A sky has no measured Z. Clear colour is replaced by an angular sky.
    glBindTextureUnit(4, env.sky);
    glBindTextureUnit(5, env.noise);
    glBindTextureUnit(6, sun[0].depth);
    glBindTextureUnit(9, sun[1].depth);
    glBindTextureUnit(7, !reflection && env.reflect ? mirror.colour() : 0);
    glDisable(GL_DEPTH_TEST);
    sky.use();
    sky.camera(lens, true);
    glUniform1i(11, env.district);
    glBindVertexArray(objects.front().mesh->vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEnable(GL_DEPTH_TEST);
    material.use();
    material.camera(lens);
    sunlight(env);
    glUniform1i(11, env.district);
    glUniform3f(12, env.half_width, env.sea_level, reflection ? -1.f : (env.reflect ? 1.f : 0.f));
    glUniform2f(13, float(lens.w), float(lens.h));
    glUniform3fv(16, 1, env.far_chart.data());
    glUniform4fv(17, 1, env.bands.data());
    glUniform1f(18, env.model_cull);
    if (env.far_chart[2] > 0) {
        // Per-exposure, per-pixel bits, including a fresh clear for the mirror.
        // Grow only, so alternating half/full resolutions never reallocate.
        if (lens.w > mask_width || lens.h > mask_height) {
            if (ownership) glDeleteTextures(1, &ownership);
            mask_width = std::max(mask_width, lens.w);
            mask_height = std::max(mask_height, lens.h);
            glCreateTextures(GL_TEXTURE_2D, 1, &ownership);
            glTextureStorage2D(ownership, 1, GL_R32UI, mask_width, mask_height);
        }
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glClearTexSubImage(ownership, 0, 0, 0, 0, lens.w, lens.h, 1, GL_RED_INTEGER,
                           GL_UNSIGNED_INT, nullptr);
        glBindImageTexture(0, ownership, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    }
    if (reflection) glEnable(GL_CLIP_DISTANCE0);
    draw(objects, false);
    if (reflection) glDisable(GL_CLIP_DISTANCE0);
    checkGL("render environment");
}

void Raster::colour(Frame &frame, const Environment &env, const std::vector<Draw> &objects) {
    require(!objects.empty(), "Empty camera draw list");
    auto lens = frame.lens;
    if (env.reflect) {
        auto l = lens;
        for (int j = 8; j <= 10; ++j) l.pose[j] = -l.pose[j];
        l.pose[11] = 2 * env.sea_level - l.pose[11];
        l.w = (lens.w + 1) / 2;
        l.h = (lens.h + 1) / 2;
        double rx = double(l.w) / lens.w, ry = double(l.h) / lens.h;
        l.fx *= rx;
        l.cx *= rx;
        l.fy *= ry;
        l.cy *= ry;
        mirror.start(l.w, l.h, false);
        pass(l, env, objects, true);
    }
    if (context.samples) {
        coverage.start(lens.w, lens.h, false, context.samples);
        pass(lens, env, objects, false);
        main.start(lens.w, lens.h);
        glDisable(GL_DEPTH_TEST);
        glBindTextureUnit(8, coverage.colour());
        resolve.use();
        glDrawArrays(GL_TRIANGLES, 0, 3);
    } else {
        main.start(lens.w, lens.h);
        pass(lens, env, objects, false);
    }
    main.process(frame.stream, [&](const float4 *pixels) { frame.geometry(pixels, !env.district); });
}
} // namespace rw
