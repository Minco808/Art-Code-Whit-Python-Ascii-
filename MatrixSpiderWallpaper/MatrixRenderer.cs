using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

namespace MatrixSpiderWallpaper;

/// <summary>
/// High-performance 60 FPS unsafe 32bpp Matrix ASCII & Neon Bloom renderer backed by a GDI DIBSection.
/// Supports both opaque Desktop Wallpaper mode (BitBlt) and per-pixel alpha Overlay mode (UpdateLayeredWindow).
/// </summary>
internal sealed class MatrixRenderer : IDisposable
{
    private const int GlowDiv = 4; // 1/4-res glow buffer (480x270 for 1080p) = super fast cinematic neon bloom!

    private readonly GlyphAtlas _atlas;

    public int Width { get; private set; }
    public int Height { get; private set; }
    public IntPtr MemoryDC { get; private set; }

    private IntPtr _hBitmap;
    private IntPtr _hOldBitmap;
    private unsafe uint* _pixels;

    private int _glowW;
    private int _glowH;
    private float[] _glowR = Array.Empty<float>();
    private float[] _glowG = Array.Empty<float>();
    private float[] _glowB = Array.Empty<float>();
    private float[] _glowTmp = Array.Empty<float>();

    private int _gridCols;
    private int _gridRows;

    public MatrixRenderer(GlyphAtlas atlas, int width, int height)
    {
        _atlas = atlas;
        Resize(width, height);
    }

    public unsafe void Resize(int width, int height)
    {
        width = Math.Max(320, width);
        height = Math.Max(240, height);
        if (width == Width && height == Height && _hBitmap != IntPtr.Zero) return;

        ReleaseSurface();

        Width = width;
        Height = height;
        _gridCols = Math.Max(1, Width / GlyphAtlas.CellW);
        _gridRows = Math.Max(1, Height / GlyphAtlas.CellH);

        _glowW = (Width + GlowDiv - 1) / GlowDiv;
        _glowH = (Height + GlowDiv - 1) / GlowDiv;
        int glowLen = _glowW * _glowH;
        _glowR = new float[glowLen];
        _glowG = new float[glowLen];
        _glowB = new float[glowLen];
        _glowTmp = new float[glowLen];

        IntPtr screenDc = NativeMethods.GetDC(IntPtr.Zero);
        MemoryDC = NativeMethods.CreateCompatibleDC(screenDc);
        NativeMethods.ReleaseDC(IntPtr.Zero, screenDc);

        var bmi = new NativeMethods.BITMAPINFO();
        bmi.bmiHeader.biSize = (uint)Marshal.SizeOf<NativeMethods.BITMAPINFOHEADER>();
        bmi.bmiHeader.biWidth = Width;
        bmi.bmiHeader.biHeight = -Height; // Top-down DIB
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = NativeMethods.BI_RGB;

        _hBitmap = NativeMethods.CreateDIBSection(
            MemoryDC, ref bmi, NativeMethods.DIB_RGB_COLORS, out IntPtr bits, IntPtr.Zero, 0);
        _hOldBitmap = NativeMethods.SelectObject(MemoryDC, _hBitmap);
        _pixels = (uint*)bits.ToPointer();
    }

    public unsafe void Render(SpiderEngine engine, AppSettings settings, bool transparentBackground)
    {
        if (_pixels == null) return;

        int totalPixels = Width * Height;
        var pixelSpan = new Span<uint>(_pixels, totalPixels);

        // 1. Clear framebuffer (deep Matrix void in Wallpaper mode, fully transparent in Overlay mode)
        uint bgColor = transparentBackground ? 0x00000000u : 0xFF020703u;
        pixelSpan.Fill(bgColor);

        // Clear low-res glow accumulation buffers
        Array.Clear(_glowR);
        Array.Clear(_glowG);
        Array.Clear(_glowB);

        // 2. Subtle CRT vignette / Matrix digital rain (Wallpaper mode only)
        if (!transparentBackground && settings.MatrixRainEnabled)
        {
            RenderMatrixRain(engine, transparentBackground);
        }

        // 3. Accumulate soft neon bloom for webs, shots, spider body, legs, joints, and cursor aura
        AccumulateSceneGlow(engine, settings.SpiderScale);

        // 4. Blur 1/4-res glow buffer and composite luminous Matrix phosphor halo into framebuffer
        BlurGlowChannel(_glowR);
        BlurGlowChannel(_glowG);
        BlurGlowChannel(_glowB);
        CompositeGlow(transparentBackground);

        // 5. Render active blooming ASCII spiderwebs & flying silk tethers
        RenderWebsAndShots(engine, transparentBackground);

        // 6. Render fine silk filaments between legs + horizontal Matrix glitch streaks
        RenderLegSilkAndGlitches(engine, settings.SpiderScale, transparentBackground);

        // 7. Render the 2.5D shaded Matrix ASCII Spider (abdomen, torso, pedipalps, eyes, 8 IK legs)
        RenderAsciiSpider(engine, settings.SpiderScale, transparentBackground);

        // 8. Render drifting ASCII glitch shards & footstep sparks on top
        RenderShards(engine, transparentBackground);

        // 9. Subtle Matrix cursor radar reticle on the wallpaper (tiny non-intrusive target lock)
        if (!transparentBackground && engine.HasMouseInput)
        {
            RenderSubtleCursorLock(engine);
        }
    }

    private unsafe void RenderMatrixRain(SpiderEngine engine, bool transparentBg)
    {
        float spiderX = engine.BodyPos.X;
        float spiderY = engine.BodyPos.Y;
        float mouseX = engine.MousePos.X;
        float mouseY = engine.MousePos.Y;
        float reactRadiusSq = 250f * 250f;
        float mouseRadiusSq = 155f * 155f;

        foreach (var col in engine.RainColumns)
        {
            int cx = col.ColIndex;
            int px = cx * GlyphAtlas.CellW;
            if (px + GlyphAtlas.CellW > Width) continue;

            int headRow = (int)MathF.Floor(col.HeadRow);
            int startRow = Math.Max(0, headRow - col.TrailLength);
            int endRow = Math.Min(_gridRows - 1, headRow);

            for (int r = startRow; r <= endRow; r++)
            {
                float distFromHead = col.HeadRow - r;
                if (distFromHead < 0f || distFromHead > col.TrailLength) continue;

                float t = 1f - (distFromHead / col.TrailLength); // 1 at head, 0 at tail
                float intensity = MathF.Pow(t, 1.65f) * col.BrightnessScale;

                int py = r * GlyphAtlas.CellH;
                float cellCenterX = px + GlyphAtlas.CellW * 0.5f;
                float cellCenterY = py + GlyphAtlas.CellH * 0.5f;

                // Interactive Matrix flare when spider or cursor passes nearby!
                float dxS = cellCenterX - spiderX;
                float dyS = cellCenterY - spiderY;
                float dSqS = dxS * dxS + dyS * dyS;
                float boost = 0f;
                if (dSqS < reactRadiusSq)
                {
                    boost = MathF.Max(boost, (1f - MathF.Sqrt(dSqS) / 250f) * 0.72f);
                }

                if (engine.HasMouseInput)
                {
                    float dxM = cellCenterX - mouseX;
                    float dyM = cellCenterY - mouseY;
                    float dSqM = dxM * dxM + dyM * dyM;
                    if (dSqM < mouseRadiusSq)
                    {
                        boost = MathF.Max(boost, (1f - MathF.Sqrt(dSqM) / 155f) * 0.40f);
                    }
                }

                byte rr, gg, bb;
                if (r == headRow)
                {
                    // Luminous pale-mint Matrix leading head
                    float h = MathF.Min(1f, 0.76f * col.BrightnessScale + boost);
                    rr = (byte)(125 * h);
                    gg = (byte)(245 * h);
                    bb = (byte)(145 * h);
                }
                else
                {
                    // Classic dark-emerald Matrix digital rain (readable desktop icons, vivid Matrix feel!)
                    float v = MathF.Min(1f, intensity * 0.76f + boost * 0.90f);
                    rr = (byte)(28 * boost);
                    gg = (byte)(215 * v);
                    bb = (byte)(52 * v);
                }

                if (gg < 12) continue;

                char ch = col.Chars[r];
                if (boost > 0.35f)
                {
                    // Scramble nearby glyphs dynamically
                    int hash = ((cx * 73856093) ^ (r * 19349663) ^ ((int)(engine.Time * 22f) * 83492791)) & 0x7FFFFFFF;
                    ch = GlyphAtlas.MatrixRainChars[hash % GlyphAtlas.MatrixRainChars.Length];
                }

                BlitGlyphAdditive(px, py, ch, rr, gg, bb, transparentBg);
            }
        }
    }

    private void AccumulateSceneGlow(SpiderEngine engine, float scale)
    {
        Vec2 abdProj = new Vec3(engine.AbdomenPos.X, engine.AbdomenPos.Y, engine.BodyZ * 1.08f).Project();
        Vec2 bodyProj = new Vec3(engine.BodyPos.X, engine.BodyPos.Y, engine.BodyZ).Project();
        Vec2 mouthProj = new Vec3(engine.MouthPos.X, engine.MouthPos.Y, engine.BodyZ * 0.9f).Project();

        // Rich Matrix green aura around spider body
        AddGlowDisc(abdProj.X, abdProj.Y, 64f * scale, 0.06f, 0.52f, 0.16f);
        AddGlowDisc(bodyProj.X, bodyProj.Y, 54f * scale, 0.08f, 0.60f, 0.20f);

        if (engine.MuzzleFlash > 0.02f)
        {
            AddGlowDisc(mouthProj.X, mouthProj.Y, 68f * scale * engine.MuzzleFlash,
                0.45f * engine.MuzzleFlash, 1.15f * engine.MuzzleFlash, 0.55f * engine.MuzzleFlash);
        }

        // Glow along every leg segment + incandescent joint/claw blooms!
        for (int i = 0; i < SpiderEngine.LegCount; i++)
        {
            var leg = engine.Legs[i];
            Vec2 p0 = leg.Coxa.Project();
            Vec2 p1 = leg.FemurMid.Project();
            Vec2 p2 = leg.Knee.Project();
            Vec2 p3 = leg.TibiaMid.Project();
            Vec2 p4 = leg.Claw.Project();

            AddGlowSegment(p0, p2, 22f * scale, 0.04f, 0.34f, 0.11f);
            AddGlowSegment(p2, p4, 18f * scale, 0.04f, 0.30f, 0.10f);

            // Bright knee apex halo
            AddGlowDisc(p2.X, p2.Y, 26f * scale, 0.10f, 0.52f, 0.18f);

            // Glowing foot claw node (extra bright when freshly planted!)
            float clawBoost = 0.45f + leg.LandingFlash * 0.85f;
            AddGlowDisc(p4.X, p4.Y, (18f + leg.LandingFlash * 16f) * scale,
                0.15f * clawBoost, 0.65f * clawBoost, 0.25f * clawBoost);
        }

        // Glow for active silk shots
        foreach (var shot in engine.ActiveShots)
        {
            float alpha = shot.Impacted ? MathF.Max(0f, 1f - shot.TetherAge / shot.TetherMaxAge) : 1f;
            AddGlowSegment(shot.StartPos, shot.CurrentPos, 16f * scale, 0.05f * alpha, 0.42f * alpha, 0.15f * alpha);
            if (!shot.Impacted)
            {
                AddGlowDisc(shot.CurrentPos.X, shot.CurrentPos.Y, 34f * scale, 0.35f, 0.95f, 0.45f);
            }
        }

        // Glow for active blooming spiderwebs
        foreach (var web in engine.ActiveWebs)
        {
            float fade = ComputeWebFade(web);
            float bloom = ComputeWebBloom(web);
            float r = web.Radius * bloom;
            float hubGlow = (0.55f + web.PulseBoost * 0.55f) * fade;
            AddGlowDisc(web.Center.X, web.Center.Y, r * 0.46f, 0.08f * hubGlow, 0.58f * hubGlow, 0.20f * hubGlow);
            AddGlowDisc(web.Center.X, web.Center.Y, r * 1.05f, 0.01f * fade, 0.16f * fade, 0.05f * fade);
        }
    }

    private void AddGlowDisc(float x, float y, float radius, float r, float g, float b)
    {
        float gx = x / GlowDiv;
        float gy = y / GlowDiv;
        float gr = MathF.Max(1.5f, radius / GlowDiv);
        int minX = Math.Max(0, (int)MathF.Floor(gx - gr));
        int maxX = Math.Min(_glowW - 1, (int)MathF.Ceiling(gx + gr));
        int minY = Math.Max(0, (int)MathF.Floor(gy - gr));
        int maxY = Math.Min(_glowH - 1, (int)MathF.Ceiling(gy + gr));
        float invR2 = 1f / (gr * gr);

        for (int py = minY; py <= maxY; py++)
        {
            float dy = py - gy;
            float dy2 = dy * dy;
            int row = py * _glowW;
            for (int px = minX; px <= maxX; px++)
            {
                float dx = px - gx;
                float d2 = (dx * dx + dy2) * invR2;
                if (d2 >= 1f) continue;
                float falloff = 1f - d2;
                falloff *= falloff;
                int idx = row + px;
                _glowR[idx] += r * falloff;
                _glowG[idx] += g * falloff;
                _glowB[idx] += b * falloff;
            }
        }
    }

    private void AddGlowSegment(Vec2 start, Vec2 end, float radius, float r, float g, float b)
    {
        float dist = (end - start).Length();
        int steps = Math.Clamp((int)(dist / (radius * 0.65f)), 2, 16);
        for (int i = 0; i <= steps; i++)
        {
            float t = i / (float)steps;
            Vec2 p = Vec2.Lerp(start, end, t);
            AddGlowDisc(p.X, p.Y, radius, r * 0.55f, g * 0.55f, b * 0.55f);
        }
    }

    private void BlurGlowChannel(float[] buf)
    {
        // Fast separable 3-tap blur (H then V) on 1/4-res buffer
        int w = _glowW;
        int h = _glowH;
        var tmp = _glowTmp;

        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            tmp[row] = buf[row] * 0.7f + buf[row + 1] * 0.3f;
            for (int x = 1; x < w - 1; x++)
            {
                tmp[row + x] = (buf[row + x - 1] + buf[row + x] * 2f + buf[row + x + 1]) * 0.25f;
            }
            tmp[row + w - 1] = buf[row + w - 1] * 0.7f + buf[row + w - 2] * 0.3f;
        }

        for (int x = 0; x < w; x++)
        {
            buf[x] = tmp[x] * 0.7f + tmp[w + x] * 0.3f;
            int last = (h - 1) * w + x;
            buf[last] = tmp[last] * 0.7f + tmp[last - w] * 0.3f;
        }

        for (int y = 1; y < h - 1; y++)
        {
            int row = y * w;
            int up = row - w;
            int dn = row + w;
            for (int x = 0; x < w; x++)
            {
                buf[row + x] = (tmp[up + x] + tmp[row + x] * 2f + tmp[dn + x]) * 0.25f;
            }
        }
    }

    private unsafe void CompositeGlow(bool transparentBg)
    {
        int w = Width;
        int h = Height;
        int gw = _glowW;
        int gh = _glowH;

        for (int gy = 0; gy < gh; gy++)
        {
            int grow = gy * gw;
            int y0 = gy * GlowDiv;
            int y1 = Math.Min(h, y0 + GlowDiv);
            int gyNext = Math.Min(gh - 1, gy + 1) * gw;

            for (int gx = 0; gx < gw; gx++)
            {
                int idx00 = grow + gx;
                float g00 = _glowG[idx00];
                int gxNext = Math.Min(gw - 1, gx + 1);
                float g10 = _glowG[grow + gxNext];
                float g01 = _glowG[gyNext + gx];
                float g11 = _glowG[gyNext + gxNext];

                // Skip empty glow tiles completely (90%+ of screen!)
                if (g00 + g10 + g01 + g11 < 0.008f) continue;

                float r00 = _glowR[idx00], r10 = _glowR[grow + gxNext], r01 = _glowR[gyNext + gx], r11 = _glowR[gyNext + gxNext];
                float b00 = _glowB[idx00], b10 = _glowB[grow + gxNext], b01 = _glowB[gyNext + gx], b11 = _glowB[gyNext + gxNext];

                int x0 = gx * GlowDiv;
                int x1 = Math.Min(w, x0 + GlowDiv);

                for (int y = y0; y < y1; y++)
                {
                    float fy = (y - y0) * 0.25f;
                    float ify = 1f - fy;
                    uint* rowPtr = _pixels + y * w;

                    for (int x = x0; x < x1; x++)
                    {
                        float fx = (x - x0) * 0.25f;
                        float ifx = 1f - fx;

                        float w00 = ifx * ify;
                        float w10 = fx * ify;
                        float w01 = ifx * fy;
                        float w11 = fx * fy;

                        float fr = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
                        float fg = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
                        float fb = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;

                        // Soft tone curve so bloom never washes out into harsh flat rectangles
                        int addR = (int)(MathF.Min(1f, fr / (1f + fr * 0.7f)) * 185f);
                        int addG = (int)(MathF.Min(1f, fg / (1f + fg * 0.55f)) * 210f);
                        int addB = (int)(MathF.Min(1f, fb / (1f + fb * 0.7f)) * 160f);

                        if ((addR | addG | addB) == 0) continue;

                        if (!transparentBg)
                        {
                            uint dst = rowPtr[x];
                            int db = (int)(dst & 0xFF) + addB;
                            int dg = (int)((dst >> 8) & 0xFF) + addG;
                            int dr = (int)((dst >> 16) & 0xFF) + addR;
                            if (db > 255) db = 255;
                            if (dg > 255) dg = 255;
                            if (dr > 255) dr = 255;
                            rowPtr[x] = 0xFF000000u | ((uint)dr << 16) | ((uint)dg << 8) | (uint)db;
                        }
                        else
                        {
                            // Premultiplied alpha glow for UpdateLayeredWindow overlay mode
                            int a = Math.Min(200, (int)(addG * 0.85f));
                            uint dst = rowPtr[x];
                            int da = Math.Min(255, (int)((dst >> 24) & 0xFF) + a);
                            int dr = Math.Min(da, (int)((dst >> 16) & 0xFF) + (addR * a >> 8));
                            int dg = Math.Min(da, (int)((dst >> 8) & 0xFF) + (addG * a >> 8));
                            int db = Math.Min(da, (int)(dst & 0xFF) + (addB * a >> 8));
                            rowPtr[x] = ((uint)da << 24) | ((uint)dr << 16) | ((uint)dg << 8) | (uint)db;
                        }
                    }
                }
            }
        }
    }

    private unsafe void RenderWebsAndShots(SpiderEngine engine, bool transparentBg)
    {
        // 1. Render blooming radial & spiral ASCII spiderwebs
        foreach (var web in engine.ActiveWebs)
        {
            float fade = ComputeWebFade(web);
            if (fade <= 0.01f) continue;

            float bloom = ComputeWebBloom(web);
            float pulse = 1f + web.PulseBoost * 0.55f;
            int n = web.SpokeAngles.Length;

            // Inter-web bridge strands
            foreach (var bridgeTarget in web.BridgeTargets)
            {
                DrawCurvedSilkStrand(web.Center, bridgeTarget, sag: 24f, fade * 0.52f, engine.Time, transparentBg, drawChars: true);
            }

            // Radial spokes (thin neon silk line + ASCII characters at nodes!)
            for (int s = 0; s < n; s++)
            {
                float ang = web.SpokeAngles[s];
                float len = web.SpokeLengths[s] * bloom;
                Vec2 tip = new(web.Center.X + MathF.Cos(ang) * len, web.Center.Y + MathF.Sin(ang) * len);

                byte sr = (byte)Math.Clamp(45 * fade * pulse, 0, 220);
                byte sg = (byte)Math.Clamp(235 * fade * pulse, 0, 255);
                byte sb = (byte)Math.Clamp(85 * fade * pulse, 0, 220);

                DrawAdditiveLine(web.Center.X, web.Center.Y, tip.X, tip.Y, sr, sg, sb, transparentBg);

                // ASCII spoke characters along the spoke
                char spokeChar = AngleToAsciiSlash(ang);
                for (int k = 1; k <= web.RingCount; k++)
                {
                    float frac = k / (float)(web.RingCount + 0.35f);
                    float px = web.Center.X + MathF.Cos(ang) * (len * frac);
                    float py = web.Center.Y + MathF.Sin(ang) * (len * frac);

                    // Snap to ASCII cell grid for crisp Matrix look
                    int cx = ((int)(px / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                    int cy = ((int)(py / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                    float ringFade = fade * (1.05f - frac * 0.32f);

                    char nodeChar = (k == 1) ? '#' : (k == web.RingCount ? '*' : spokeChar);
                    byte cr = (byte)Math.Clamp((k == 1 ? 150 : 50) * ringFade * pulse, 0, 255);
                    byte cg = (byte)Math.Clamp(255 * ringFade * pulse, 0, 255);
                    byte cb = (byte)Math.Clamp((k == 1 ? 170 : 95) * ringFade * pulse, 0, 255);
                    BlitGlyphAdditive(cx, cy, nodeChar, cr, cg, cb, transparentBg);
                }

                // Anchor glyph at outer spoke tip
                int tipCx = ((int)(tip.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                int tipCy = ((int)(tip.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                BlitGlyphAdditive(tipCx, tipCy, '+', (byte)(40 * fade), (byte)(210 * fade), (byte)(75 * fade), transparentBg);
            }

            // Concentric scalloped spiral silk rings between adjacent spokes
            for (int r = 1; r <= web.RingCount; r++)
            {
                float frac = MathF.Pow(r / (float)(web.RingCount + 0.35f), 0.92f);
                float ringAlpha = fade * (0.95f - frac * 0.25f) * pulse;

                for (int s = 0; s < n; s++)
                {
                    int next = (s + 1) % n;
                    float angA = web.SpokeAngles[s];
                    float angB = web.SpokeAngles[next];
                    float lenA = web.SpokeLengths[s] * bloom * frac;
                    float lenB = web.SpokeLengths[next] * bloom * frac;

                    Vec2 pA = new(web.Center.X + MathF.Cos(angA) * lenA, web.Center.Y + MathF.Sin(angA) * lenA);
                    Vec2 pB = new(web.Center.X + MathF.Cos(angB) * lenB, web.Center.Y + MathF.Sin(angB) * lenB);

                    // Scallop inward toward web center just like a real orb-weaver spiderweb!
                    Vec2 mid = Vec2.Lerp(pA, pB, 0.5f);
                    Vec2 toCenter = web.Center - mid;
                    Vec2 ctrl = mid + toCenter * 0.14f;

                    byte rr = (byte)Math.Clamp(35 * ringAlpha, 0, 200);
                    byte gg = (byte)Math.Clamp(215 * ringAlpha, 0, 255);
                    byte bb = (byte)Math.Clamp(72 * ringAlpha, 0, 195);

                    DrawAdditiveLine(pA.X, pA.Y, ctrl.X, ctrl.Y, rr, gg, bb, transparentBg);
                    DrawAdditiveLine(ctrl.X, ctrl.Y, pB.X, pB.Y, rr, gg, bb, transparentBg);

                    // Mid-span ASCII silk weave symbol on outer rings
                    if (r >= 2 && (r + s) % 2 == 0)
                    {
                        int mcx = ((int)(ctrl.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                        int mcy = ((int)(ctrl.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                        char weaveChar = (r % 2 == 0) ? '~' : ':';
                        BlitGlyphAdditive(mcx, mcy, weaveChar, (byte)(25 * ringAlpha), (byte)(185 * ringAlpha), (byte)(55 * ringAlpha), transparentBg);
                    }
                }
            }

            // Blazing incandescent ASCII center hub ($ / @ / #)
            int hubCx = ((int)(web.Center.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
            int hubCy = ((int)(web.Center.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
            byte hr = (byte)Math.Clamp(210 * fade * pulse, 0, 255);
            byte hg = (byte)Math.Clamp(255 * fade * pulse, 0, 255);
            byte hb = (byte)Math.Clamp(220 * fade * pulse, 0, 255);
            BlitGlyphAdditive(hubCx, hubCy, '@', hr, hg, hb, transparentBg);
        }

        // 2. Render flying web shots & vibrating silk tether lines!
        foreach (var shot in engine.ActiveShots)
        {
            float alpha = shot.Impacted ? MathF.Max(0f, 1f - shot.TetherAge / shot.TetherMaxAge) : 1f;
            if (alpha <= 0.01f) continue;

            Vec2 a = shot.StartPos;
            Vec2 b = shot.CurrentPos;
            Vec2 d = b - a;
            float len = d.Length();
            if (len < 2f) continue;

            float nx = -d.Y / len;
            float ny = d.X / len;

            // Standing-wave plucked guitar-string vibration along the silk thread!
            float amp = (shot.Impacted ? (1f - shot.TetherAge / shot.TetherMaxAge) * 14f : 8f);
            int segs = Math.Clamp((int)(len / 14f), 6, 42);
            Vec2 prev = a;

            for (int i = 1; i <= segs; i++)
            {
                float t = i / (float)segs;
                float env = MathF.Sin(t * MathF.PI);
                float wave = MathF.Sin(t * MathF.PI * 3f + shot.WavePhase) * amp * env;
                Vec2 cur = Vec2.Lerp(a, b, t) + new Vec2(nx * wave, ny * wave);

                byte lr = (byte)(120 * alpha);
                byte lg = (byte)(255 * alpha);
                byte lb = (byte)(145 * alpha);
                DrawAdditiveLine(prev.X, prev.Y, cur.X, cur.Y, lr, lg, lb, transparentBg);

                // Dense glowing ASCII glyphs riding along the silk bolt!
                if (i % 2 == 0)
                {
                    int gx = ((int)(cur.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                    int gy = ((int)(cur.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                    char c = !shot.Impacted && i >= segs - 2 ? '$' : (i % 4 == 0 ? '*' : '~');
                    BlitGlyphAdditive(gx, gy, c, (byte)(145 * alpha), (byte)(255 * alpha), (byte)(165 * alpha), transparentBg);
                }

                prev = cur;
            }

            // Blazing silk bolt head while in flight
            if (!shot.Impacted)
            {
                int bx = ((int)(b.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                int by = ((int)(b.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                BlitGlyphAdditive(bx, by, '$', 235, 255, 240, transparentBg);
                BlitGlyphAdditive(bx - GlyphAtlas.CellW, by, '#', 95, 255, 130, transparentBg);
                BlitGlyphAdditive(bx + GlyphAtlas.CellW, by, '#', 95, 255, 130, transparentBg);
            }
        }
    }

    private unsafe void DrawCurvedSilkStrand(Vec2 a, Vec2 b, float sag, float alpha, float time, bool transparentBg, bool drawChars)
    {
        int segs = 14;
        Vec2 prev = a;
        byte r = (byte)(35 * alpha);
        byte g = (byte)(210 * alpha);
        byte bl = (byte)(70 * alpha);
        float sway = MathF.Sin(time * 2.1f + a.X * 0.01f) * 5f;

        for (int i = 1; i <= segs; i++)
        {
            float t = i / (float)segs;
            float arch = MathF.Sin(t * MathF.PI) * (sag + sway);
            Vec2 cur = Vec2.Lerp(a, b, t);
            cur.Y += arch;
            DrawAdditiveLine(prev.X, prev.Y, cur.X, cur.Y, r, g, bl, transparentBg);
            if (drawChars && i % 4 == 0)
            {
                int cx = ((int)(cur.X / GlyphAtlas.CellW)) * GlyphAtlas.CellW;
                int cy = ((int)(cur.Y / GlyphAtlas.CellH)) * GlyphAtlas.CellH;
                BlitGlyphAdditive(cx, cy, ':', (byte)(25 * alpha), (byte)(165 * alpha), (byte)(50 * alpha), transparentBg);
            }
            prev = cur;
        }
    }

    private unsafe void RenderLegSilkAndGlitches(SpiderEngine engine, float scale, bool transparentBg)
    {
        // Signature video detail: subtle glowing silk filaments spanning between spider joints & claws!
        for (int i = 0; i < SpiderEngine.LegCount; i++)
        {
            var leg = engine.Legs[i];
            Vec2 p0 = leg.Coxa.Project();
            Vec2 p2 = leg.Knee.Project();
            Vec2 p4 = leg.Claw.Project();

            // Crisp glowing skeletal highlight filament right along the leg bones
            DrawAdditiveLine(p0.X, p0.Y, p2.X, p2.Y, 45, 225, 90, transparentBg);
            DrawAdditiveLine(p2.X, p2.Y, p4.X, p4.Y, 35, 205, 80, transparentBg);

            // Delicate wispy silk thread connecting adjacent leg knees on the same side
            if (i + 2 < SpiderEngine.LegCount)
            {
                Vec2 nextKnee = engine.Legs[i + 2].Knee.Project();
                DrawAdditiveLine(p2.X, p2.Y, nextKnee.X, nextKnee.Y, 12, 82, 26, transparentBg);
            }
        }

        // Front targeting laser-silk threads when spider is close to mouse cursor (like frame_20!)
        if (engine.HasMouseInput)
        {
            float distToCursor = (engine.MousePos - engine.HeadPos).Length();
            if (distToCursor < 185f * scale)
            {
                float prox = 1f - distToCursor / (185f * scale);
                Vec2 f0 = engine.Legs[0].Claw.Project();
                Vec2 f1 = engine.Legs[1].Claw.Project();
                byte r = (byte)(65 * prox);
                byte g = (byte)(220 * prox);
                byte b = (byte)(95 * prox);
                DrawAdditiveLine(f0.X, f0.Y, engine.MousePos.X, engine.MousePos.Y, r, g, b, transparentBg);
                DrawAdditiveLine(f1.X, f1.Y, engine.MousePos.X, engine.MousePos.Y, r, g, b, transparentBg);
            }
        }

        // Signature video detail: sharp horizontal Matrix glitch scanlines around the spider!
        foreach (var streak in engine.Streaks)
        {
            float life = 1f - (streak.Age / streak.MaxAge);
            float alpha = life * streak.Intensity;
            int y = (int)streak.Y;
            if (y < 0 || y >= Height) continue;
            int x0 = Math.Max(0, (int)(streak.X - streak.Length * 0.5f));
            int x1 = Math.Min(Width - 1, (int)(streak.X + streak.Length * 0.5f));
            if (x1 <= x0) continue;

            byte sr = (byte)(40 * alpha);
            byte sg = (byte)(215 * alpha);
            byte sb = (byte)(75 * alpha);

            uint* rowPtr = _pixels + y * Width;
            for (int x = x0; x <= x1; x++)
            {
                float edge = 1f - MathF.Abs(((x - x0) / (float)(x1 - x0)) * 2f - 1f);
                byte er = (byte)(sr * edge);
                byte eg = (byte)(sg * edge);
                byte eb = (byte)(sb * edge);
                BlendPixelAdditive(rowPtr + x, er, eg, eb, transparentBg);
            }
        }
    }

    /// <summary>
    /// Rasterizes the 2.5D sculptural ASCII spider onto the crisp monospace grid:
    /// incandescent white-mint core ($#@%) fading into vivid Matrix neon green (%&*+=) and deep emerald halo (:~.).
    /// </summary>
    private unsafe void RenderAsciiSpider(SpiderEngine engine, float scale, bool transparentBg)
    {
        // Compute tight bounding box around all body parts + legs so we only evaluate ~2,000 cells!
        float minX = engine.BodyPos.X;
        float maxX = engine.BodyPos.X;
        float minY = engine.BodyPos.Y;
        float maxY = engine.BodyPos.Y;

        void Expand(Vec2 p, float pad)
        {
            if (p.X - pad < minX) minX = p.X - pad;
            if (p.X + pad > maxX) maxX = p.X + pad;
            if (p.Y - pad < minY) minY = p.Y - pad;
            if (p.Y + pad > maxY) maxY = p.Y + pad;
        }

        Vec2 abdProj = new Vec3(engine.AbdomenPos.X, engine.AbdomenPos.Y, engine.BodyZ * 1.12f).Project();
        Vec2 bodyProj = new Vec3(engine.BodyPos.X, engine.BodyPos.Y, engine.BodyZ).Project();
        Vec2 headProj = new Vec3(engine.HeadPos.X, engine.HeadPos.Y, engine.BodyZ * 0.94f).Project();
        Vec2 lpProj = new Vec3(engine.LeftPalpTip.X, engine.LeftPalpTip.Y, engine.BodyZ * 0.72f).Project();
        Vec2 rpProj = new Vec3(engine.RightPalpTip.X, engine.RightPalpTip.Y, engine.BodyZ * 0.72f).Project();

        Expand(abdProj, 65f * scale);
        Expand(bodyProj, 55f * scale);
        Expand(lpProj, 24f * scale);
        Expand(rpProj, 24f * scale);

        Span<Vec2> legP0 = stackalloc Vec2[8];
        Span<Vec2> legP1 = stackalloc Vec2[8];
        Span<Vec2> legP2 = stackalloc Vec2[8];
        Span<Vec2> legP3 = stackalloc Vec2[8];
        Span<Vec2> legP4 = stackalloc Vec2[8];

        for (int i = 0; i < SpiderEngine.LegCount; i++)
        {
            var leg = engine.Legs[i];
            legP0[i] = leg.Coxa.Project();
            legP1[i] = leg.FemurMid.Project();
            legP2[i] = leg.Knee.Project();
            legP3[i] = leg.TibiaMid.Project();
            legP4[i] = leg.Claw.Project();
            Expand(legP0[i], 28f * scale);
            Expand(legP2[i], 28f * scale);
            Expand(legP4[i], 26f * scale);
        }

        int c0 = Math.Clamp((int)MathF.Floor(minX / GlyphAtlas.CellW), 0, _gridCols - 1);
        int c1 = Math.Clamp((int)MathF.Ceiling(maxX / GlyphAtlas.CellW), 0, _gridCols - 1);
        int r0 = Math.Clamp((int)MathF.Floor(minY / GlyphAtlas.CellH), 0, _gridRows - 1);
        int r1 = Math.Clamp((int)MathF.Ceiling(maxY / GlyphAtlas.CellH), 0, _gridRows - 1);

        // Precompute trig for oriented ellipsoids
        float cosH = MathF.Cos(engine.Heading);
        float sinH = MathF.Sin(engine.Heading);
        float cosA = MathF.Cos(engine.AbdomenHeading);
        float sinA = MathF.Sin(engine.AbdomenHeading);

        float abdRx = 38f * scale;
        float abdRy = 26f * scale;
        float cepRx = 22f * scale;
        float cepRy = 16.5f * scale;

        float legR_Coxa = 6.8f * scale;
        float legR_Knee = 7.8f * scale;
        float legR_Mid = 5.0f * scale;
        float legR_Claw = 2.8f * scale;

        int animTick = (int)(engine.Time * 14f);

        for (int r = r0; r <= r1; r++)
        {
            float py = r * GlyphAtlas.CellH + GlyphAtlas.CellH * 0.5f;
            int cellY = r * GlyphAtlas.CellH;

            for (int c = c0; c <= c1; c++)
            {
                float px = c * GlyphAtlas.CellW + GlyphAtlas.CellW * 0.5f;
                float bestVal = 0f;
                float coreVal = 0f;
                bool isSpecialHighlight = false;

                // 1. Abdomen 3D shaded ellipsoid + subtle dorsal Matrix hourglass/chevron bands
                {
                    float dx = px - abdProj.X;
                    float dy = py - abdProj.Y;
                    float lx = dx * cosA + dy * sinA;
                    float ly = -dx * sinA + dy * cosA;
                    float nx = lx / abdRx;
                    float ny = ly / abdRy;
                    float d = MathF.Sqrt(nx * nx + ny * ny);
                    if (d < 1.38f)
                    {
                        float val = MathF.Max(0f, 1.18f - d * 0.88f);
                        if (d < 1.0f)
                        {
                            // 3D dome shading + dorsal cybernetic ridge bands
                            float dome = MathF.Sqrt(MathF.Max(0f, 1f - d * d));
                            float chevron = 0.86f + 0.16f * MathF.Cos((nx * 6.5f - MathF.Abs(ny) * 2.2f));
                            float cVal = dome * chevron;
                            if (cVal > coreVal) coreVal = cVal;
                            val = MathF.Max(val, 0.35f + cVal * 0.85f);
                        }
                        if (val > bestVal) bestVal = val;
                    }
                }

                // 2. Cephalothorax (armored torso/head)
                {
                    float dx = px - bodyProj.X;
                    float dy = py - bodyProj.Y;
                    float lx = dx * cosH + dy * sinH;
                    float ly = -dx * sinH + dy * cosH;
                    float nx = lx / cepRx;
                    float ny = ly / cepRy;
                    float d = MathF.Sqrt(nx * nx + ny * ny);
                    if (d < 1.36f)
                    {
                        float val = MathF.Max(0f, 1.16f - d * 0.86f);
                        if (d < 1.0f)
                        {
                            float dome = MathF.Sqrt(MathF.Max(0f, 1f - d * d));
                            if (dome > coreVal) coreVal = dome;
                            val = MathF.Max(val, 0.38f + dome * 0.84f);
                        }
                        if (val > bestVal) bestVal = val;
                    }
                }

                // 3. Pedipalps (front articulated fangs)
                EvalCapsule(px, py, headProj, lpProj, 5.5f * scale, 2.8f * scale, ref bestVal, ref coreVal);
                EvalCapsule(px, py, headProj, rpProj, 5.5f * scale, 2.8f * scale, ref bestVal, ref coreVal);

                // 4. All 8 Articulated 4-Segment IK Legs!
                for (int i = 0; i < SpiderEngine.LegCount; i++)
                {
                    // Quick AABB rejection per leg for speed
                    float lminX = MathF.Min(MathF.Min(legP0[i].X, legP2[i].X), legP4[i].X) - 22f * scale;
                    float lmaxX = MathF.Max(MathF.Max(legP0[i].X, legP2[i].X), legP4[i].X) + 22f * scale;
                    if (px < lminX || px > lmaxX) continue;
                    float lminY = MathF.Min(MathF.Min(legP0[i].Y, legP2[i].Y), legP4[i].Y) - 22f * scale;
                    float lmaxY = MathF.Max(MathF.Max(legP0[i].Y, legP2[i].Y), legP4[i].Y) + 22f * scale;
                    if (py < lminY || py > lmaxY) continue;

                    EvalCapsule(px, py, legP0[i], legP1[i], legR_Coxa, legR_Knee * 0.92f, ref bestVal, ref coreVal);
                    EvalCapsule(px, py, legP1[i], legP2[i], legR_Knee * 0.92f, legR_Knee, ref bestVal, ref coreVal);
                    EvalCapsule(px, py, legP2[i], legP3[i], legR_Knee * 0.88f, legR_Mid, ref bestVal, ref coreVal);
                    EvalCapsule(px, py, legP3[i], legP4[i], legR_Mid, legR_Claw, ref bestVal, ref coreVal);

                    // Incandescent knee apex node & claw contact spark!
                    float dk = MathF.Sqrt((px - legP2[i].X) * (px - legP2[i].X) + (py - legP2[i].Y) * (py - legP2[i].Y));
                    if (dk < 9.5f * scale)
                    {
                        float kv = 1.0f - dk / (9.5f * scale);
                        if (kv > coreVal) coreVal = MathF.Min(1f, kv * 1.15f);
                        if (kv > bestVal) bestVal = kv;
                    }

                    float dc = MathF.Sqrt((px - legP4[i].X) * (px - legP4[i].X) + (py - legP4[i].Y) * (py - legP4[i].Y));
                    float clawRad = (7.5f + engine.Legs[i].LandingFlash * 5f) * scale;
                    if (dc < clawRad)
                    {
                        float cv = (1.0f - dc / clawRad) * (1.0f + engine.Legs[i].LandingFlash * 0.5f);
                        if (cv > coreVal) { coreVal = MathF.Min(1f, cv * 1.25f); isSpecialHighlight = true; }
                        if (cv > bestVal) bestVal = cv;
                    }
                }

                if (bestVal < 0.14f) continue;

                // Choose crisp ASCII character based on 3D density & subtle animated shimmer (matching video's $$$#%&*+:)
                int hash = ((c * 374761393) ^ (r * 668265263) ^ ((animTick / 2) * 1274126177)) & 0x7FFFFFFF;
                char ch;
                byte rr, gg, bb;

                if (coreVal > 0.56f || isSpecialHighlight)
                {
                    // Blazing incandescent white-mint core (dense '$' and '#' just like the viral video!)
                    float hot = Math.Clamp((coreVal - 0.56f) / 0.44f, 0f, 1f);
                    ch = (hash % 5 == 0)
                        ? GlyphAtlas.SpiderCoreChars[hash % GlyphAtlas.SpiderCoreChars.Length]
                        : '$';
                    rr = (byte)(185 + hot * 70);
                    gg = 255;
                    bb = (byte)(198 + hot * 57);
                }
                else if (bestVal > 0.48f)
                {
                    // Vibrant electric Matrix green mid-layer
                    float t = Math.Clamp((bestVal - 0.48f) / 0.52f, 0f, 1f);
                    ch = GlyphAtlas.SpiderMidChars[hash % GlyphAtlas.SpiderMidChars.Length];
                    rr = (byte)(25 + t * 95);
                    gg = (byte)(220 + t * 35);
                    bb = (byte)(55 + t * 85);
                }
                else
                {
                    // Deep emerald ASCII aura / edge shimmer
                    float t = Math.Clamp((bestVal - 0.14f) / 0.34f, 0f, 1f);
                    ch = GlyphAtlas.SpiderEdgeChars[hash % GlyphAtlas.SpiderEdgeChars.Length];
                    rr = (byte)(8 * t);
                    gg = (byte)(75 + t * 145);
                    bb = (byte)(18 + t * 42);
                }

                BlitGlyphCrisp(c * GlyphAtlas.CellW, cellY, ch, rr, gg, bb, transparentBg);
            }
        }

        // Render two intense blazing Matrix eyes right on the front brow of the cephalothorax!
        float eyeFwd = 19f * scale;
        float eyeSep = 7.5f * scale;
        Vec2 eyeL = new(bodyProj.X + cosH * eyeFwd - sinH * eyeSep, bodyProj.Y + sinH * eyeFwd + cosH * eyeSep);
        Vec2 eyeR = new(bodyProj.X + cosH * eyeFwd + sinH * eyeSep, bodyProj.Y + sinH * eyeFwd - cosH * eyeSep);
        DrawBrightDot(eyeL.X, eyeL.Y, 2.6f * scale, 240, 255, 245, transparentBg);
        DrawBrightDot(eyeR.X, eyeR.Y, 2.6f * scale, 240, 255, 245, transparentBg);
    }

    private static void EvalCapsule(
        float px, float py, Vec2 a, Vec2 b, float rA, float rB,
        ref float bestVal, ref float coreVal)
    {
        float abx = b.X - a.X;
        float aby = b.Y - a.Y;
        float abLenSq = abx * abx + aby * aby;
        float t = abLenSq > 1e-4f
            ? Math.Clamp(((px - a.X) * abx + (py - a.Y) * aby) / abLenSq, 0f, 1f)
            : 0f;

        float cx = a.X + abx * t;
        float cy = a.Y + aby * t;
        float dx = px - cx;
        float dy = py - cy;
        float dist = MathF.Sqrt(dx * dx + dy * dy);
        float radius = rA + (rB - rA) * t;

        if (dist < radius * 1.65f)
        {
            float norm = dist / MathF.Max(1f, radius);
            float val = MathF.Max(0f, 1.15f - norm * 0.72f);
            if (val > bestVal) bestVal = val;

            if (norm < 1.0f)
            {
                float cVal = MathF.Sqrt(MathF.Max(0f, 1f - norm * norm));
                if (cVal > coreVal) coreVal = cVal;
            }
        }
    }

    private unsafe void RenderShards(SpiderEngine engine, bool transparentBg)
    {
        foreach (var shard in engine.Shards)
        {
            float fade = 1f - (shard.Age / shard.MaxAge);
            float alpha = fade * shard.Intensity;
            int px = (int)shard.X - GlyphAtlas.CellW / 2;
            int py = (int)shard.Y - GlyphAtlas.CellH / 2;

            byte r, g, b;
            if (shard.BrightCore)
            {
                r = (byte)(185 * alpha);
                g = (byte)(255 * alpha);
                b = (byte)(195 * alpha);
            }
            else
            {
                r = (byte)(22 * alpha);
                g = (byte)(225 * alpha);
                b = (byte)(68 * alpha);
            }

            BlitGlyphAdditive(px, py, shard.Glyph, r, g, b, transparentBg);
        }
    }

    private unsafe void RenderSubtleCursorLock(SpiderEngine engine)
    {
        // Minimal translucent Matrix brackets around the mouse pointer on the wallpaper
        float mx = engine.MousePos.X;
        float my = engine.MousePos.Y;
        float pulse = 0.55f + 0.25f * MathF.Sin(engine.Time * 5.0f);
        byte r = (byte)(20 * pulse);
        byte g = (byte)(140 * pulse);
        byte b = (byte)(45 * pulse);
        float rad = 16f;
        float tick = 5f;

        // 4 subtle corner ticks
        DrawAdditiveLine(mx - rad, my - rad, mx - rad + tick, my - rad, r, g, b, false);
        DrawAdditiveLine(mx - rad, my - rad, mx - rad, my - rad + tick, r, g, b, false);

        DrawAdditiveLine(mx + rad, my - rad, mx + rad - tick, my - rad, r, g, b, false);
        DrawAdditiveLine(mx + rad, my - rad, mx + rad, my - rad + tick, r, g, b, false);

        DrawAdditiveLine(mx - rad, my + rad, mx - rad + tick, my + rad, r, g, b, false);
        DrawAdditiveLine(mx - rad, my + rad, mx - rad, my + rad - tick, r, g, b, false);

        DrawAdditiveLine(mx + rad, my + rad, mx + rad - tick, my + rad, r, g, b, false);
        DrawAdditiveLine(mx + rad, my + rad, mx + rad, my + rad - tick, r, g, b, false);
    }

    private unsafe void DrawBrightDot(float cx, float cy, float radius, byte r, byte g, byte b, bool transparentBg)
    {
        int x0 = Math.Max(0, (int)MathF.Floor(cx - radius));
        int x1 = Math.Min(Width - 1, (int)MathF.Ceiling(cx + radius));
        int y0 = Math.Max(0, (int)MathF.Floor(cy - radius));
        int y1 = Math.Min(Height - 1, (int)MathF.Ceiling(cy + radius));
        float r2 = radius * radius;

        for (int y = y0; y <= y1; y++)
        {
            uint* row = _pixels + y * Width;
            float dy = y - cy;
            for (int x = x0; x <= x1; x++)
            {
                float dx = x - cx;
                float d2 = dx * dx + dy * dy;
                if (d2 > r2) continue;
                float f = 1f - MathF.Sqrt(d2) / radius;
                BlendPixelAdditive(row + x, (byte)(r * f), (byte)(g * f), (byte)(b * f), transparentBg);
            }
        }
    }

    private unsafe void DrawAdditiveLine(float x0, float y0, float x1, float y1, byte r, byte g, byte b, bool transparentBg)
    {
        float dx = x1 - x0;
        float dy = y1 - y0;
        float steps = MathF.Max(MathF.Abs(dx), MathF.Abs(dy));
        if (steps < 1f) return;

        float sx = dx / steps;
        float sy = dy / steps;
        float x = x0;
        float y = y0;
        int count = (int)steps;
        int w = Width;
        int h = Height;

        for (int i = 0; i <= count; i++)
        {
            int ix = (int)x;
            int iy = (int)y;
            if ((uint)ix < (uint)w && (uint)iy < (uint)h)
            {
                BlendPixelAdditive(_pixels + iy * w + ix, r, g, b, transparentBg);
            }
            x += sx;
            y += sy;
        }
    }

    private unsafe void BlitGlyphAdditive(int px, int py, char ch, byte r, byte g, byte b, bool transparentBg)
    {
        if (px < -GlyphAtlas.CellW || py < -GlyphAtlas.CellH || px >= Width || py >= Height) return;
        byte[] mask = _atlas.GetMask(ch);
        int w = Width;
        int h = Height;

        fixed (byte* mPtr = mask)
        {
            for (int y = 0; y < GlyphAtlas.CellH; y++)
            {
                int dy = py + y;
                if ((uint)dy >= (uint)h) continue;
                uint* dstRow = _pixels + dy * w;
                byte* srcRow = mPtr + y * GlyphAtlas.CellW;

                for (int x = 0; x < GlyphAtlas.CellW; x++)
                {
                    int dx = px + x;
                    if ((uint)dx >= (uint)w) continue;
                    byte a = srcRow[x];
                    if (a == 0) continue;

                    byte ar = (byte)((r * a) >> 8);
                    byte ag = (byte)((g * a) >> 8);
                    byte ab = (byte)((b * a) >> 8);
                    BlendPixelAdditive(dstRow + dx, ar, ag, ab, transparentBg);
                }
            }
        }
    }

    private unsafe void BlitGlyphCrisp(int px, int py, char ch, byte r, byte g, byte b, bool transparentBg)
    {
        if (px < -GlyphAtlas.CellW || py < -GlyphAtlas.CellH || px >= Width || py >= Height) return;
        byte[] mask = _atlas.GetMask(ch);
        int w = Width;
        int h = Height;

        fixed (byte* mPtr = mask)
        {
            for (int y = 0; y < GlyphAtlas.CellH; y++)
            {
                int dy = py + y;
                if ((uint)dy >= (uint)h) continue;
                uint* dstRow = _pixels + dy * w;
                byte* srcRow = mPtr + y * GlyphAtlas.CellW;

                for (int x = 0; x < GlyphAtlas.CellW; x++)
                {
                    int dx = px + x;
                    if ((uint)dx >= (uint)w) continue;
                    byte a = srcRow[x];
                    if (a < 8) continue;

                    if (!transparentBg)
                    {
                        uint dst = dstRow[dx];
                        int db = (int)(dst & 0xFF);
                        int dg = (int)((dst >> 8) & 0xFF);
                        int dr = (int)((dst >> 16) & 0xFF);

                        int ia = 255 - a;
                        int nr = Math.Min(255, ((dr * ia) >> 8) + ((r * a) >> 8) + ((r * a) >> 10));
                        int ng = Math.Min(255, ((dg * ia) >> 8) + ((g * a) >> 8) + ((g * a) >> 10));
                        int nb = Math.Min(255, ((db * ia) >> 8) + ((b * a) >> 8) + ((b * a) >> 10));
                        dstRow[dx] = 0xFF000000u | ((uint)nr << 16) | ((uint)ng << 8) | (uint)nb;
                    }
                    else
                    {
                        // Premultiplied alpha overwrite-blend for transparent desktop overlay mode
                        int na = Math.Max(a, (int)((dstRow[dx] >> 24) & 0xFF));
                        int pr = Math.Min(na, (r * a) >> 8);
                        int pg = Math.Min(na, (g * a) >> 8);
                        int pb = Math.Min(na, (b * a) >> 8);
                        uint dst = dstRow[dx];
                        int ia = 255 - a;
                        int nr = Math.Min(na, pr + (((int)((dst >> 16) & 0xFF) * ia) >> 8));
                        int ng = Math.Min(na, pg + (((int)((dst >> 8) & 0xFF) * ia) >> 8));
                        int nb = Math.Min(na, pb + (((int)(dst & 0xFF) * ia) >> 8));
                        dstRow[dx] = ((uint)na << 24) | ((uint)nr << 16) | ((uint)ng << 8) | (uint)nb;
                    }
                }
            }
        }
    }

    private static unsafe void BlendPixelAdditive(uint* pixel, byte r, byte g, byte b, bool transparentBg)
    {
        uint dst = *pixel;
        if (!transparentBg)
        {
            int db = (int)(dst & 0xFF) + b;
            int dg = (int)((dst >> 8) & 0xFF) + g;
            int dr = (int)((dst >> 16) & 0xFF) + r;
            if (db > 255) db = 255;
            if (dg > 255) dg = 255;
            if (dr > 255) dr = 255;
            *pixel = 0xFF000000u | ((uint)dr << 16) | ((uint)dg << 8) | (uint)db;
        }
        else
        {
            int addA = Math.Max(r, Math.Max(g, b));
            int da = Math.Min(255, (int)((dst >> 24) & 0xFF) + addA);
            int dr = Math.Min(da, (int)((dst >> 16) & 0xFF) + r);
            int dg = Math.Min(da, (int)((dst >> 8) & 0xFF) + g);
            int db = Math.Min(da, (int)(dst & 0xFF) + b);
            *pixel = ((uint)da << 24) | ((uint)dr << 16) | ((uint)dg << 8) | (uint)db;
        }
    }

    private static float ComputeWebFade(SpiderWeb web)
    {
        float remaining = web.MaxAge - web.Age;
        if (remaining <= 0f) return 0f;
        if (remaining < 2.2f) return remaining / 2.2f;
        return 1f;
    }

    private static float ComputeWebBloom(SpiderWeb web)
    {
        if (web.Age >= web.BloomTime) return 1f;
        float t = Math.Clamp(web.Age / web.BloomTime, 0f, 1f);
        // Elastic spring overshoot for juicy web-splat feel!
        float back = 1f - MathF.Pow(1f - t, 3f);
        float bounce = MathF.Sin(t * MathF.PI) * 0.11f;
        return Math.Clamp(back + bounce, 0.05f, 1.12f);
    }

    private static char AngleToAsciiSlash(float angle)
    {
        float deg = ((angle * 180f / MathF.PI) % 180f + 180f) % 180f;
        if (deg < 22.5f || deg >= 157.5f) return '-';
        if (deg < 67.5f) return '\\';
        if (deg < 112.5f) return '|';
        return '/';
    }

    /// <summary>
    /// Saves the current rendered framebuffer directly to a PNG file (for visual verification / snapshots).
    /// </summary>
    public unsafe void SavePng(string path)
    {
        if (_pixels == null) return;
        using var bmp = new Bitmap(Width, Height, PixelFormat.Format32bppArgb);
        var data = bmp.LockBits(new Rectangle(0, 0, Width, Height), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        try
        {
            long bytes = (long)Width * Height * 4;
            Buffer.MemoryCopy(_pixels, data.Scan0.ToPointer(), bytes, bytes);
        }
        finally
        {
            bmp.UnlockBits(data);
        }
        bmp.Save(path, ImageFormat.Png);
    }

    private void ReleaseSurface()
    {
        if (MemoryDC != IntPtr.Zero)
        {
            if (_hOldBitmap != IntPtr.Zero)
            {
                NativeMethods.SelectObject(MemoryDC, _hOldBitmap);
                _hOldBitmap = IntPtr.Zero;
            }
            if (_hBitmap != IntPtr.Zero)
            {
                NativeMethods.DeleteObject(_hBitmap);
                _hBitmap = IntPtr.Zero;
            }
            NativeMethods.DeleteDC(MemoryDC);
            MemoryDC = IntPtr.Zero;
        }
        unsafe { _pixels = null; }
    }

    public void Dispose()
    {
        ReleaseSurface();
    }
}
