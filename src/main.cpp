#include <SDL.h>
#define GL_SILENCE_DEPRECATION
#include <OpenGL/gl3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float smoothstep(float edge0, float edge1, float x) {
    const float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }
Vec2 operator/(Vec2 a, float s) { return {a.x / s, a.y / s}; }

float dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
float length(Vec2 v) { return std::sqrt(dot(v, v)); }
Vec2 normalize(Vec2 v) {
    const float len = length(v);
    return len > 1e-6f ? v / len : Vec2{0.0f, 0.0f};
}

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 operator/(Vec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }

float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}
float length(Vec3 v) { return std::sqrt(dot(v, v)); }
Vec3 normalize(Vec3 v) {
    const float len = length(v);
    return len > 1e-6f ? v / len : Vec3{0.0f, 0.0f, 0.0f};
}

struct Color {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

Color operator+(Color a, Color b) { return {a.r + b.r, a.g + b.g, a.b + b.b}; }
Color operator*(Color a, float s) { return {a.r * s, a.g * s, a.b * s}; }

Color mix(Color a, Color b, float t) {
    return a * (1.0f - t) + b * t;
}

uint32_t pack(Color c) {
    auto to_byte = [](float v) -> uint32_t {
        v = std::pow(clampf(v, 0.0f, 1.0f), 1.0f / 2.2f);
        return static_cast<uint32_t>(v * 255.0f + 0.5f);
    };
    const uint32_t r = to_byte(c.r);
    const uint32_t g = to_byte(c.g);
    const uint32_t b = to_byte(c.b);
    return 0xff000000u | (r << 16u) | (g << 8u) | b;
}

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash01(uint32_t x) {
    return static_cast<float>(hash_u32(x) & 0x00ffffffu) / static_cast<float>(0x01000000u);
}

struct Settings {
    Vec3 black_hole{0.0f, 0.0f, 0.0f};
    float mass = 0.46f;
    float horizon = 0.55f;
    float disk_inner = 0.72f;
    float disk_outer = 2.95f;
    int steps = 150;
    float step_size = 0.052f;
    float yaw = 0.22f;
    float pitch = 0.07f;
    bool auto_orbit = false;
    int mode = 1;
};

struct RayState3 {
    Vec3 p;
    Vec3 v;
};

struct Deriv3 {
    Vec3 dp;
    Vec3 dv;
};

Deriv3 derivative3(const RayState3& s, float mass, Vec3 black_hole) {
    const Vec3 rel = s.p - black_hole;
    const float r2 = dot(rel, rel) + 0.035f;
    const float inv_r = 1.0f / std::sqrt(r2);
    const float inv_r3 = inv_r * inv_r * inv_r;
    const Vec3 gravity = rel * (-mass * inv_r3);
    const Vec3 transverse = gravity - s.v * dot(gravity, s.v);
    return {s.v, transverse};
}

RayState3 add_scaled(const RayState3& s, const Deriv3& d, float h) {
    return {s.p + d.dp * h, normalize(s.v + d.dv * h)};
}

void rk4_step(RayState3& s, float h, float mass, Vec3 black_hole) {
    const Deriv3 k1 = derivative3(s, mass, black_hole);
    const Deriv3 k2 = derivative3(add_scaled(s, k1, h * 0.5f), mass, black_hole);
    const Deriv3 k3 = derivative3(add_scaled(s, k2, h * 0.5f), mass, black_hole);
    const Deriv3 k4 = derivative3(add_scaled(s, k3, h), mass, black_hole);

    const Vec3 dp = (k1.dp + k2.dp * 2.0f + k3.dp * 2.0f + k4.dp) * (h / 6.0f);
    const Vec3 dv = (k1.dv + k2.dv * 2.0f + k3.dv * 2.0f + k4.dv) * (h / 6.0f);
    s.p = s.p + dp;
    s.v = normalize(s.v + dv);
}

Color starfield(Vec3 dir) {
    dir = normalize(dir);
    const float t = clampf(dir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    Color base = mix({0.005f, 0.008f, 0.020f}, {0.025f, 0.018f, 0.055f}, t);

    const float u = std::atan2(dir.z, dir.x) / (2.0f * kPi) + 0.5f;
    const float v = std::acos(clampf(dir.y, -1.0f, 1.0f)) / kPi;
    const int gx = static_cast<int>(std::floor(u * 420.0f));
    const int gy = static_cast<int>(std::floor(v * 210.0f));
    const float fx = u * 420.0f - static_cast<float>(gx);
    const float fy = v * 210.0f - static_cast<float>(gy);

    const uint32_t h = hash_u32(static_cast<uint32_t>(gx * 1973 + gy * 9277));
    const float chance = hash01(h);
    if (chance > 0.985f) {
        const float cx = hash01(h ^ 0x51f15eedu);
        const float cy = hash01(h ^ 0x9e3779b9u);
        const float d = std::sqrt((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy));
        const float glow = std::exp(-d * d * 95.0f) * (0.45f + 1.4f * hash01(h ^ 0xa511e9b3u));
        const Color tint = mix({0.75f, 0.86f, 1.0f}, {1.0f, 0.72f, 0.42f}, hash01(h ^ 0x1234567u));
        base = base + tint * glow;
    }

    return base;
}

Color disk_color(Vec3 hit_rel, Vec3 ray_dir, const Settings& settings) {
    const float r = std::sqrt(hit_rel.x * hit_rel.x + hit_rel.z * hit_rel.z);
    const float radial = clampf((r - settings.disk_inner) / (settings.disk_outer - settings.disk_inner), 0.0f, 1.0f);
    const float angle = std::atan2(hit_rel.z, hit_rel.x);
    const float bands = 0.5f + 0.5f * std::sin(angle * 18.0f + r * 19.0f);
    const float noise = hash01(static_cast<uint32_t>((angle + kPi) * 5000.0f + r * 3000.0f));

    Color inner = {1.0f, 0.86f, 0.48f};
    Color mid = {1.0f, 0.32f, 0.10f};
    Color outer = {0.35f, 0.08f, 0.035f};
    Color c = radial < 0.45f
        ? mix(inner, mid, radial / 0.45f)
        : mix(mid, outer, (radial - 0.45f) / 0.55f);

    const Vec3 tangent = normalize(Vec3{-hit_rel.z, 0.0f, hit_rel.x});
    const float doppler = 0.68f + 0.65f * smoothstep(-0.9f, 0.9f, dot(tangent, ray_dir * -1.0f));
    const float density = (0.70f + 0.35f * bands) * (0.88f + 0.24f * noise);
    const float fade = smoothstep(settings.disk_outer, settings.disk_outer * 0.78f, r)
        * smoothstep(settings.disk_inner, settings.disk_inner * 1.18f, r);
    return c * (density * doppler * fade);
}

Color trace_ray(Vec3 origin, Vec3 dir, const Settings& settings) {
    RayState3 ray{origin, normalize(dir)};
    float min_r = 1e9f;

    for (int i = 0; i < settings.steps; ++i) {
        const Vec3 previous = ray.p;
        const float previous_y = previous.y - settings.black_hole.y;
        rk4_step(ray, settings.step_size, settings.mass, settings.black_hole);

        const Vec3 ray_rel = ray.p - settings.black_hole;
        const float r = length(ray_rel);
        min_r = std::min(min_r, r);
        if (r < settings.horizon) {
            const float edge = smoothstep(settings.horizon * 0.72f, settings.horizon, min_r);
            return {0.002f * edge, 0.001f * edge, 0.003f * edge};
        }

        const float current_y = ray.p.y - settings.black_hole.y;
        if ((previous_y <= 0.0f && current_y > 0.0f) || (previous_y >= 0.0f && current_y < 0.0f)) {
            const float denom = previous_y - current_y;
            if (std::fabs(denom) > 1e-6f) {
                const float t = previous_y / denom;
                const Vec3 hit = previous + (ray.p - previous) * t;
                const Vec3 hit_rel = hit - settings.black_hole;
                const float disk_r = std::sqrt(hit_rel.x * hit_rel.x + hit_rel.z * hit_rel.z);
                if (disk_r >= settings.disk_inner && disk_r <= settings.disk_outer) {
                    const float lens_glow = 0.14f * smoothstep(2.4f, settings.horizon, min_r);
                    return disk_color(hit_rel, ray.v, settings) + Color{lens_glow, lens_glow * 0.62f, lens_glow * 0.25f};
                }
            }
        }

        if (dot(ray_rel, ray_rel) > 130.0f && dot(ray_rel, ray.v) > 0.0f) {
            break;
        }
    }

    Color bg = starfield(ray.v);
    const float ring = smoothstep(1.65f, settings.horizon * 1.08f, min_r);
    bg = bg + Color{0.34f, 0.23f, 0.12f} * ring;
    return bg;
}

void camera_basis(const Settings& settings, Vec3& origin, Vec3& right, Vec3& up, Vec3& forward) {
    const float radius = 6.3f;
    const float cp = std::cos(settings.pitch);
    origin = {
        radius * std::sin(settings.yaw) * cp,
        radius * std::sin(settings.pitch) + 0.22f,
        -radius * std::cos(settings.yaw) * cp,
    };
    const Vec3 target{0.0f, 0.05f, 0.0f};
    forward = normalize(target - origin);
    right = normalize(cross(forward, {0.0f, 1.0f, 0.0f}));
    up = normalize(cross(right, forward));
}

void move_black_hole_screen(Settings& settings, int dx, int dy, int render_h, int window_scale) {
    const float sx = static_cast<float>(dx) / static_cast<float>(window_scale);
    const float sy = static_cast<float>(dy) / static_cast<float>(window_scale);
    if (settings.mode == 2) {
        const float world_per_pixel = 7.0f / static_cast<float>(render_h);
        settings.black_hole.x += sx * world_per_pixel;
        settings.black_hole.y -= sy * world_per_pixel;
        return;
    }

    Vec3 origin;
    Vec3 right;
    Vec3 up;
    Vec3 forward;
    camera_basis(settings, origin, right, up, forward);
    const float world_per_pixel = 4.8f / static_cast<float>(render_h);
    settings.black_hole = settings.black_hole + right * (sx * world_per_pixel) - up * (sy * world_per_pixel);
}

void set_horizon(Settings& settings, float horizon) {
    settings.horizon = clampf(horizon, 0.25f, 1.15f);
    settings.disk_inner = std::max(settings.disk_inner, settings.horizon * 1.28f);
    settings.disk_outer = std::max(settings.disk_outer, settings.disk_inner + 1.0f);
}

void render_lensing(std::vector<uint32_t>& pixels, int w, int h, const Settings& settings) {
    Vec3 origin;
    Vec3 right;
    Vec3 up;
    Vec3 forward;
    camera_basis(settings, origin, right, up, forward);

    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const float fov = std::tan(62.0f * kPi / 180.0f * 0.5f);

    auto render_rows = [&](int y_begin, int y_end) {
    for (int y = y_begin; y < y_end; ++y) {
        for (int x = 0; x < w; ++x) {
            const float px = ((static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f) * aspect * fov;
            const float py = (1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f) * fov;
            const Vec3 dir = normalize(forward + right * px + up * py);
            Color c = trace_ray(origin, dir, settings);

            const float vignette = 1.0f - 0.24f * clampf((px * px / (aspect * aspect) + py * py), 0.0f, 1.0f);
            c = c * vignette;
            pixels[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = pack(c);
        }
    }
    };

    const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const int thread_count = std::min<int>(static_cast<int>(hw_threads), std::max(1, h / 16));
    if (thread_count <= 1) {
        render_rows(0, h);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(thread_count));
    for (int i = 0; i < thread_count; ++i) {
        const int y_begin = h * i / thread_count;
        const int y_end = h * (i + 1) / thread_count;
        workers.emplace_back(render_rows, y_begin, y_end);
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

struct RayState2 {
    Vec2 p;
    Vec2 v;
};

struct Deriv2 {
    Vec2 dp;
    Vec2 dv;
};

Deriv2 derivative2(const RayState2& s, float mass, Vec2 black_hole) {
    const Vec2 rel = s.p - black_hole;
    const float r2 = dot(rel, rel) + 0.035f;
    const float inv_r = 1.0f / std::sqrt(r2);
    const Vec2 gravity = rel * (-mass * inv_r * inv_r * inv_r);
    const Vec2 transverse = gravity - s.v * dot(gravity, s.v);
    return {s.v, transverse};
}

RayState2 add_scaled(const RayState2& s, const Deriv2& d, float h) {
    return {s.p + d.dp * h, normalize(s.v + d.dv * h)};
}

void rk4_step(RayState2& s, float h, float mass, Vec2 black_hole) {
    const Deriv2 k1 = derivative2(s, mass, black_hole);
    const Deriv2 k2 = derivative2(add_scaled(s, k1, h * 0.5f), mass, black_hole);
    const Deriv2 k3 = derivative2(add_scaled(s, k2, h * 0.5f), mass, black_hole);
    const Deriv2 k4 = derivative2(add_scaled(s, k3, h), mass, black_hole);
    const Vec2 dp = (k1.dp + k2.dp * 2.0f + k3.dp * 2.0f + k4.dp) * (h / 6.0f);
    const Vec2 dv = (k1.dv + k2.dv * 2.0f + k3.dv * 2.0f + k4.dv) * (h / 6.0f);
    s.p = s.p + dp;
    s.v = normalize(s.v + dv);
}

void set_pixel(std::vector<uint32_t>& pixels, int w, int h, int x, int y, Color c) {
    if (x < 0 || x >= w || y < 0 || y >= h) {
        return;
    }
    pixels[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = pack(c);
}

void draw_line(std::vector<uint32_t>& pixels, int w, int h, int x0, int y0, int x1, int y1, Color c) {
    const int dx = std::abs(x1 - x0);
    const int sx = x0 < x1 ? 1 : -1;
    const int dy = -std::abs(y1 - y0);
    const int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;

    while (true) {
        set_pixel(pixels, w, h, x0, y0, c);
        if (x0 == x1 && y0 == y1) {
            break;
        }
        const int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void draw_circle(std::vector<uint32_t>& pixels, int w, int h, Vec2 center, float radius, Color c) {
    const int cx = static_cast<int>(center.x);
    const int cy = static_cast<int>(center.y);
    const int r = static_cast<int>(radius);
    for (int y = -r; y <= r; ++y) {
        for (int x = -r; x <= r; ++x) {
            const float d = std::sqrt(static_cast<float>(x * x + y * y));
            if (d <= radius) {
                set_pixel(pixels, w, h, cx + x, cy + y, c);
            }
        }
    }
}

void render_ray_trails(std::vector<uint32_t>& pixels, int w, int h, const Settings& settings) {
    std::fill(pixels.begin(), pixels.end(), pack({0.004f, 0.006f, 0.014f}));
    const float scale = static_cast<float>(std::min(w, h)) / 7.0f;
    const Vec2 center{w * 0.5f, h * 0.5f};
    const Vec2 black_hole{settings.black_hole.x, settings.black_hole.y};

    auto to_screen = [&](Vec2 p) -> Vec2 {
        return {center.x + p.x * scale, center.y - p.y * scale};
    };

    for (int gx = -4; gx <= 4; ++gx) {
        const Vec2 a = to_screen({static_cast<float>(gx), -3.2f});
        const Vec2 b = to_screen({static_cast<float>(gx), 3.2f});
        draw_line(pixels, w, h, static_cast<int>(a.x), static_cast<int>(a.y), static_cast<int>(b.x), static_cast<int>(b.y), {0.015f, 0.018f, 0.033f});
    }
    for (int gy = -3; gy <= 3; ++gy) {
        const Vec2 a = to_screen({-4.4f, static_cast<float>(gy)});
        const Vec2 b = to_screen({4.4f, static_cast<float>(gy)});
        draw_line(pixels, w, h, static_cast<int>(a.x), static_cast<int>(a.y), static_cast<int>(b.x), static_cast<int>(b.y), {0.015f, 0.018f, 0.033f});
    }

    const Vec2 black_hole_screen = to_screen(black_hole);
    draw_circle(pixels, w, h, black_hole_screen, settings.horizon * scale, {0.0f, 0.0f, 0.0f});
    draw_circle(pixels, w, h, black_hole_screen, settings.horizon * scale * 1.08f, {0.035f, 0.018f, 0.006f});
    draw_circle(pixels, w, h, black_hole_screen, settings.horizon * scale * 0.95f, {0.0f, 0.0f, 0.0f});

    const int ray_count = 35;
    for (int i = 0; i < ray_count; ++i) {
        const float y0 = -2.55f + 5.10f * static_cast<float>(i) / static_cast<float>(ray_count - 1);
        RayState2 ray{{-4.2f, y0}, normalize(Vec2{1.0f, 0.0f})};
        Vec2 previous = to_screen(ray.p);
        bool swallowed = false;

        for (int step = 0; step < 430; ++step) {
            rk4_step(ray, 0.028f, settings.mass * 1.32f, black_hole);
            const Vec2 current = to_screen(ray.p);
            const float fade = static_cast<float>(step) / 430.0f;
            const Color c = mix({0.35f, 0.70f, 1.0f}, {1.0f, 0.42f, 0.10f}, fade);
            draw_line(
                pixels,
                w,
                h,
                static_cast<int>(previous.x),
                static_cast<int>(previous.y),
                static_cast<int>(current.x),
                static_cast<int>(current.y),
                c * (0.45f + 0.55f * fade));
            previous = current;
            if (length(ray.p - black_hole) < settings.horizon) {
                swallowed = true;
                break;
            }
            if (ray.p.x > 4.4f || std::fabs(ray.p.y) > 3.4f) {
                break;
            }
        }

        if (swallowed) {
            const Vec2 end = to_screen(ray.p);
            draw_circle(pixels, w, h, end, 2.0f, {1.0f, 0.15f, 0.05f});
        }
    }
}

bool save_ppm(const std::string& path, const std::vector<uint32_t>& pixels, int w, int h) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) {
        return false;
    }
    std::fprintf(file, "P6\n%d %d\n255\n", w, h);
    for (uint32_t p : pixels) {
        const unsigned char rgb[3] = {
            static_cast<unsigned char>((p >> 16u) & 0xffu),
            static_cast<unsigned char>((p >> 8u) & 0xffu),
            static_cast<unsigned char>(p & 0xffu),
        };
        std::fwrite(rgb, 1, 3, file);
    }
    std::fclose(file);
    return true;
}

void update_title(SDL_Window* window, const Settings& settings) {
    const std::string mode = settings.mode == 2 ? "2D RK4 ray trails" : "3D lensing disk";
    const std::string title = "Black Hole Lensing - " + mode
        + " | mass " + std::to_string(settings.mass).substr(0, 4)
        + " | steps " + std::to_string(settings.steps)
        + " | drag move, wheel/+/- mass, ,/. size, R reset, S save";
    SDL_SetWindowTitle(window, title.c_str());
}

const char* kFullscreenVertexShader = R"GLSL(
#version 150 core
in vec2 a_pos;
out vec2 v_uv;

void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)GLSL";

const char* kTextureFragmentShader = R"GLSL(
#version 150 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    fragColor = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y));
}
)GLSL";

const char* kLensingFragmentShader = R"GLSL(
#version 150 core
uniform vec2 u_resolution;
uniform vec3 u_blackHole;
uniform float u_mass;
uniform float u_horizon;
uniform float u_diskInner;
uniform float u_diskOuter;
uniform int u_steps;
uniform float u_stepSize;
uniform float u_yaw;
uniform float u_pitch;

in vec2 v_uv;
out vec4 fragColor;

const float PI = 3.14159265358979323846;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float smooth01(float a, float b, float x) {
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

vec3 starfield(vec3 dir) {
    dir = normalize(dir);
    float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 base = mix(vec3(0.005, 0.008, 0.020), vec3(0.025, 0.018, 0.055), t);

    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    vec2 cell = floor(vec2(u * 420.0, v * 210.0));
    vec2 f = fract(vec2(u * 420.0, v * 210.0));
    float chance = hash12(cell);
    if (chance > 0.985) {
        vec2 center = vec2(hash12(cell + 17.0), hash12(cell + 43.0));
        float d = length(f - center);
        float glow = exp(-d * d * 95.0) * (0.45 + 1.4 * hash12(cell + 91.0));
        vec3 tint = mix(vec3(0.75, 0.86, 1.0), vec3(1.0, 0.72, 0.42), hash12(cell + 123.0));
        base += tint * glow;
    }
    return base;
}

vec3 rayDerivative(vec3 p, vec3 v) {
    vec3 rel = p - u_blackHole;
    float r2 = dot(rel, rel) + 0.035;
    float invR = inversesqrt(r2);
    vec3 gravity = rel * (-u_mass * invR * invR * invR);
    return gravity - v * dot(gravity, v);
}

void rk4Step(inout vec3 p, inout vec3 v) {
    float h = u_stepSize;
    vec3 k1p = v;
    vec3 k1v = rayDerivative(p, v);

    vec3 p2 = p + k1p * (h * 0.5);
    vec3 v2 = normalize(v + k1v * (h * 0.5));
    vec3 k2p = v2;
    vec3 k2v = rayDerivative(p2, v2);

    vec3 p3 = p + k2p * (h * 0.5);
    vec3 v3 = normalize(v + k2v * (h * 0.5));
    vec3 k3p = v3;
    vec3 k3v = rayDerivative(p3, v3);

    vec3 p4 = p + k3p * h;
    vec3 v4 = normalize(v + k3v * h);
    vec3 k4p = v4;
    vec3 k4v = rayDerivative(p4, v4);

    p += (k1p + 2.0 * k2p + 2.0 * k3p + k4p) * (h / 6.0);
    v = normalize(v + (k1v + 2.0 * k2v + 2.0 * k3v + k4v) * (h / 6.0));
}

vec3 diskColor(vec3 hitRel, vec3 rayDir) {
    float r = length(hitRel.xz);
    float radial = clamp((r - u_diskInner) / (u_diskOuter - u_diskInner), 0.0, 1.0);
    float angle = atan(hitRel.z, hitRel.x);
    float bands = 0.5 + 0.5 * sin(angle * 18.0 + r * 19.0);
    float noise = hash12(vec2(angle + PI, r) * 900.0);

    vec3 inner = vec3(1.0, 0.86, 0.48);
    vec3 mid = vec3(1.0, 0.32, 0.10);
    vec3 outer = vec3(0.35, 0.08, 0.035);
    vec3 color = radial < 0.45
        ? mix(inner, mid, radial / 0.45)
        : mix(mid, outer, (radial - 0.45) / 0.55);

    vec3 tangent = normalize(vec3(-hitRel.z, 0.0, hitRel.x));
    float doppler = 0.68 + 0.65 * smooth01(-0.9, 0.9, dot(tangent, -rayDir));
    float density = (0.70 + 0.35 * bands) * (0.88 + 0.24 * noise);
    float fade = smooth01(u_diskOuter, u_diskOuter * 0.78, r) * smooth01(u_diskInner, u_diskInner * 1.18, r);
    return color * density * doppler * fade;
}

vec3 traceRay(vec3 origin, vec3 dir) {
    vec3 p = origin;
    vec3 v = normalize(dir);
    float minR = 1.0e9;

    for (int i = 0; i < 260; ++i) {
        if (i >= u_steps) {
            break;
        }

        vec3 previous = p;
        float previousY = previous.y - u_blackHole.y;
        rk4Step(p, v);

        vec3 rel = p - u_blackHole;
        float r = length(rel);
        minR = min(minR, r);
        if (r < u_horizon) {
            float edge = smooth01(u_horizon * 0.72, u_horizon, minR);
            return vec3(0.002, 0.001, 0.003) * edge;
        }

        float currentY = p.y - u_blackHole.y;
        if ((previousY <= 0.0 && currentY > 0.0) || (previousY >= 0.0 && currentY < 0.0)) {
            float denom = previousY - currentY;
            if (abs(denom) > 0.000001) {
                float t = previousY / denom;
                vec3 hit = previous + (p - previous) * t;
                vec3 hitRel = hit - u_blackHole;
                float diskR = length(hitRel.xz);
                if (diskR >= u_diskInner && diskR <= u_diskOuter) {
                    float lensGlow = 0.14 * smooth01(2.4, u_horizon, minR);
                    return diskColor(hitRel, v) + vec3(lensGlow, lensGlow * 0.62, lensGlow * 0.25);
                }
            }
        }

        if (dot(rel, rel) > 130.0 && dot(rel, v) > 0.0) {
            break;
        }
    }

    vec3 bg = starfield(v);
    float photon = exp(-pow((minR - u_horizon * 1.22) * 9.5, 2.0));
    float broadGlow = smooth01(1.65, u_horizon * 1.08, minR);
    return bg + vec3(1.0, 0.78, 0.42) * photon * 0.65 + vec3(0.34, 0.23, 0.12) * broadGlow;
}

void main() {
    float radius = 6.3;
    float cp = cos(u_pitch);
    vec3 origin = vec3(radius * sin(u_yaw) * cp, radius * sin(u_pitch) + 0.22, -radius * cos(u_yaw) * cp);
    vec3 target = vec3(0.0, 0.05, 0.0);
    vec3 forward = normalize(target - origin);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = normalize(cross(right, forward));

    vec2 uv = gl_FragCoord.xy / u_resolution;
    float aspect = u_resolution.x / u_resolution.y;
    float fov = tan(radians(31.0));
    float px = (uv.x * 2.0 - 1.0) * aspect * fov;
    float py = (uv.y * 2.0 - 1.0) * fov;
    vec3 dir = normalize(forward + right * px + up * py);

    vec3 color = traceRay(origin, dir);
    float vignette = 1.0 - 0.24 * clamp(px * px / (aspect * aspect) + py * py, 0.0, 1.0);
    color *= vignette;
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    fragColor = vec4(color, 1.0);
}
)GLSL";

GLuint compile_shader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        GLint len = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
        std::string log(static_cast<size_t>(std::max(1, len)), '\0');
        glGetShaderInfoLog(shader, len, nullptr, log.data());
        glDeleteShader(shader);
        throw std::runtime_error("Shader compile failed: " + log);
    }
    return shader;
}

GLuint link_program(const char* vertex_source, const char* fragment_source) {
    GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source);
    GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glBindAttribLocation(program, 0, "a_pos");
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (ok != GL_TRUE) {
        GLint len = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &len);
        std::string log(static_cast<size_t>(std::max(1, len)), '\0');
        glGetProgramInfoLog(program, len, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("Program link failed: " + log);
    }
    return program;
}

void create_fullscreen_quad(GLuint& vao, GLuint& vbo) {
    const float vertices[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * static_cast<GLsizei>(sizeof(float)), nullptr);
    glBindVertexArray(0);
}

void set_lensing_uniforms(GLuint program, const Settings& settings, int w, int h) {
    glUseProgram(program);
    glUniform2f(glGetUniformLocation(program, "u_resolution"), static_cast<float>(w), static_cast<float>(h));
    glUniform3f(glGetUniformLocation(program, "u_blackHole"), settings.black_hole.x, settings.black_hole.y, settings.black_hole.z);
    glUniform1f(glGetUniformLocation(program, "u_mass"), settings.mass);
    glUniform1f(glGetUniformLocation(program, "u_horizon"), settings.horizon);
    glUniform1f(glGetUniformLocation(program, "u_diskInner"), settings.disk_inner);
    glUniform1f(glGetUniformLocation(program, "u_diskOuter"), settings.disk_outer);
    glUniform1i(glGetUniformLocation(program, "u_steps"), std::min(settings.steps, 260));
    glUniform1f(glGetUniformLocation(program, "u_stepSize"), settings.step_size);
    glUniform1f(glGetUniformLocation(program, "u_yaw"), settings.yaw);
    glUniform1f(glGetUniformLocation(program, "u_pitch"), settings.pitch);
}

void draw_fullscreen(GLuint vao) {
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
}

void render_gpu_lensing(GLuint program, GLuint vao, const Settings& settings, int w, int h) {
    glViewport(0, 0, w, h);
    glClear(GL_COLOR_BUFFER_BIT);
    set_lensing_uniforms(program, settings, w, h);
    draw_fullscreen(vao);
}

void pixels_to_rgba(const std::vector<uint32_t>& pixels, std::vector<uint8_t>& rgba) {
    rgba.resize(pixels.size() * 4);
    for (size_t i = 0; i < pixels.size(); ++i) {
        const uint32_t p = pixels[i];
        rgba[i * 4 + 0] = static_cast<uint8_t>((p >> 16u) & 0xffu);
        rgba[i * 4 + 1] = static_cast<uint8_t>((p >> 8u) & 0xffu);
        rgba[i * 4 + 2] = static_cast<uint8_t>(p & 0xffu);
        rgba[i * 4 + 3] = 0xffu;
    }
}

GLuint create_cpu_texture(int w, int h) {
    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    return texture;
}

void upload_cpu_texture(GLuint texture, const std::vector<uint8_t>& rgba, int w, int h) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
}

void render_cpu_texture(GLuint program, GLuint vao, GLuint texture, int w, int h) {
    glViewport(0, 0, w, h);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture);
    glUniform1i(glGetUniformLocation(program, "u_tex"), 0);
    draw_fullscreen(vao);
}

bool save_framebuffer_ppm(const std::string& path, int w, int h) {
    std::vector<uint8_t> raw(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, raw.data());

    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) {
        return false;
    }
    std::fprintf(file, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; --y) {
        const size_t offset = static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        std::fwrite(raw.data() + offset, 1, static_cast<size_t>(w) * 3, file);
    }
    std::fclose(file);
    return true;
}

bool init_gl_attributes() {
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_ACCELERATED_VISUAL, 1);
    return true;
}

int run_ppm(int argc, char** argv) {
    std::string path = argc >= 3 ? argv[2] : "black-hole.ppm";
    const int w = argc >= 4 ? std::max(64, std::atoi(argv[3])) : 960;
    const int h = argc >= 5 ? std::max(64, std::atoi(argv[4])) : 640;
    Settings settings;
    settings.steps = 150;
    settings.step_size = 0.052f;
    if (argc >= 8) {
        settings.black_hole = {
            static_cast<float>(std::atof(argv[5])),
            static_cast<float>(std::atof(argv[6])),
            static_cast<float>(std::atof(argv[7])),
        };
    }
    std::vector<uint32_t> pixels(static_cast<size_t>(w) * static_cast<size_t>(h));
    render_lensing(pixels, w, h, settings);
    if (!save_ppm(path, pixels, w, h)) {
        std::cerr << "Could not write " << path << "\n";
        return 1;
    }
    std::cout << "Wrote " << path << " (" << w << "x" << h << ")\n";
    return 0;
}

int run_gpu_ppm(int argc, char** argv) {
    std::string path = argc >= 3 ? argv[2] : "black-hole-gpu.ppm";
    const int w = argc >= 4 ? std::max(64, std::atoi(argv[3])) : 960;
    const int h = argc >= 5 ? std::max(64, std::atoi(argv[4])) : 640;
    Settings settings;
    if (argc >= 8) {
        settings.black_hole = {
            static_cast<float>(std::atof(argv[5])),
            static_cast<float>(std::atof(argv[6])),
            static_cast<float>(std::atof(argv[7])),
        };
    }

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }
    init_gl_attributes();

    SDL_Window* window = SDL_CreateWindow(
        "Black Hole GPU PPM",
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        w,
        h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    SDL_GLContext gl_context = SDL_GL_CreateContext(window);
    if (!gl_context) {
        std::cerr << "SDL_GL_CreateContext failed: " << SDL_GetError() << "\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    try {
        GLuint vao = 0;
        GLuint vbo = 0;
        create_fullscreen_quad(vao, vbo);
        GLuint lens_program = link_program(kFullscreenVertexShader, kLensingFragmentShader);
        render_gpu_lensing(lens_program, vao, settings, w, h);
        glFinish();
        if (!save_framebuffer_ppm(path, w, h)) {
            std::cerr << "Could not write " << path << "\n";
            glDeleteProgram(lens_program);
            glDeleteBuffers(1, &vbo);
            glDeleteVertexArrays(1, &vao);
            SDL_GL_DeleteContext(gl_context);
            SDL_DestroyWindow(window);
            SDL_Quit();
            return 1;
        }
        glDeleteProgram(lens_program);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        SDL_GL_DeleteContext(gl_context);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    SDL_GL_DeleteContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();
    std::cout << "Wrote " << path << " (" << w << "x" << h << ", GPU)\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--ppm") == 0) {
        return run_ppm(argc, argv);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--gpu-ppm") == 0) {
        return run_gpu_ppm(argc, argv);
    }

    constexpr int render_w = 420;
    constexpr int render_h = 280;
    constexpr int window_scale = 2;
    const int window_w = render_w * window_scale;
    const int window_h = render_h * window_scale;

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }
    init_gl_attributes();

    SDL_Window* window = SDL_CreateWindow(
        "Black Hole Lensing",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        window_w,
        window_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    SDL_GLContext gl_context = SDL_GL_CreateContext(window);
    if (!gl_context) {
        std::cerr << "SDL_GL_CreateContext failed: " << SDL_GetError() << "\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    SDL_GL_SetSwapInterval(1);

    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint lens_program = 0;
    GLuint texture_program = 0;
    GLuint cpu_texture = 0;
    try {
        create_fullscreen_quad(vao, vbo);
        lens_program = link_program(kFullscreenVertexShader, kLensingFragmentShader);
        texture_program = link_program(kFullscreenVertexShader, kTextureFragmentShader);
        cpu_texture = create_cpu_texture(render_w, render_h);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        if (lens_program) glDeleteProgram(lens_program);
        if (texture_program) glDeleteProgram(texture_program);
        if (cpu_texture) glDeleteTextures(1, &cpu_texture);
        if (vbo) glDeleteBuffers(1, &vbo);
        if (vao) glDeleteVertexArrays(1, &vao);
        SDL_GL_DeleteContext(gl_context);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    Settings settings;
    std::vector<uint32_t> pixels(static_cast<size_t>(render_w) * static_cast<size_t>(render_h));
    std::vector<uint8_t> cpu_rgba;
    bool running = true;
    bool cpu_texture_dirty = true;
    bool dragging_black_hole = false;
    uint32_t last_ticks = SDL_GetTicks();
    bool save_requested = false;
    update_title(window, settings);

    auto request_render = [&]() {
        if (settings.mode == 2) {
            cpu_texture_dirty = true;
        }
    };

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) {
                running = false;
            } else if (event.type == SDL_KEYDOWN) {
                switch (event.key.keysym.sym) {
                    case SDLK_ESCAPE:
                        running = false;
                        break;
                    case SDLK_1:
                        settings.mode = 1;
                        request_render();
                        break;
                    case SDLK_2:
                        settings.mode = 2;
                        request_render();
                        break;
                    case SDLK_a:
                        settings.auto_orbit = !settings.auto_orbit;
                        request_render();
                        break;
                    case SDLK_r:
                        settings.black_hole = {0.0f, 0.0f, 0.0f};
                        settings.mass = 0.46f;
                        settings.horizon = 0.55f;
                        settings.disk_inner = 0.72f;
                        settings.disk_outer = 2.95f;
                        request_render();
                        break;
                    case SDLK_LEFT:
                        settings.yaw -= 0.08f;
                        request_render();
                        break;
                    case SDLK_RIGHT:
                        settings.yaw += 0.08f;
                        request_render();
                        break;
                    case SDLK_UP:
                        settings.pitch = clampf(settings.pitch + 0.04f, -0.75f, 0.75f);
                        request_render();
                        break;
                    case SDLK_DOWN:
                        settings.pitch = clampf(settings.pitch - 0.04f, -0.75f, 0.75f);
                        request_render();
                        break;
                    case SDLK_EQUALS:
                    case SDLK_PLUS:
                        settings.mass = clampf(settings.mass + 0.035f, 0.12f, 1.0f);
                        request_render();
                        break;
                    case SDLK_MINUS:
                        settings.mass = clampf(settings.mass - 0.035f, 0.12f, 1.0f);
                        request_render();
                        break;
                    case SDLK_COMMA:
                        set_horizon(settings, settings.horizon - 0.04f);
                        request_render();
                        break;
                    case SDLK_PERIOD:
                        set_horizon(settings, settings.horizon + 0.04f);
                        request_render();
                        break;
                    case SDLK_LEFTBRACKET:
                        settings.steps = std::max(40, settings.steps - 10);
                        request_render();
                        break;
                    case SDLK_RIGHTBRACKET:
                        settings.steps = std::min(240, settings.steps + 10);
                        request_render();
                        break;
                    case SDLK_s:
                        save_requested = true;
                        break;
                    default:
                        break;
                }
                update_title(window, settings);
            } else if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT) {
                dragging_black_hole = true;
            } else if (event.type == SDL_MOUSEBUTTONUP && event.button.button == SDL_BUTTON_LEFT) {
                dragging_black_hole = false;
            } else if (event.type == SDL_MOUSEMOTION && dragging_black_hole) {
                move_black_hole_screen(settings, event.motion.xrel, event.motion.yrel, render_h, window_scale);
                request_render();
            } else if (event.type == SDL_MOUSEWHEEL) {
                settings.mass = clampf(settings.mass + static_cast<float>(event.wheel.y) * 0.025f, 0.12f, 1.0f);
                request_render();
                update_title(window, settings);
            }
        }

        const uint32_t now = SDL_GetTicks();
        const float dt = static_cast<float>(now - last_ticks) / 1000.0f;
        last_ticks = now;

        if (settings.auto_orbit && settings.mode == 1) {
            settings.yaw += dt * 0.18f;
            request_render();
        }

        int drawable_w = 0;
        int drawable_h = 0;
        SDL_GL_GetDrawableSize(window, &drawable_w, &drawable_h);
        if (drawable_w <= 0 || drawable_h <= 0) {
            drawable_w = window_w;
            drawable_h = window_h;
        }

        if (settings.mode == 1) {
            render_gpu_lensing(lens_program, vao, settings, drawable_w, drawable_h);
        } else {
            if (cpu_texture_dirty) {
                render_ray_trails(pixels, render_w, render_h, settings);
                pixels_to_rgba(pixels, cpu_rgba);
                upload_cpu_texture(cpu_texture, cpu_rgba, render_w, render_h);
                cpu_texture_dirty = false;
            }
            render_cpu_texture(texture_program, vao, cpu_texture, drawable_w, drawable_h);
        }

        if (save_requested) {
            if (save_framebuffer_ppm("black-hole-frame.ppm", drawable_w, drawable_h)) {
                std::cout << "Saved black-hole-frame.ppm\n";
            }
            save_requested = false;
        }

        SDL_GL_SwapWindow(window);
    }

    glDeleteTextures(1, &cpu_texture);
    glDeleteProgram(texture_program);
    glDeleteProgram(lens_program);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    SDL_GL_DeleteContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
