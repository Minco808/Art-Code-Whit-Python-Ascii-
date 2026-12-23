using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;

namespace MatrixSpiderWallpaper;

/// <summary>
/// Pre-rasterizes bold monospace ASCII and half-width Matrix Katakana glyphs
/// into compact 8-bit alpha masks for ultra-fast lock-free compositing at 60 FPS.
/// </summary>
internal sealed class GlyphAtlas
{
    public const int CellW = 7;
    public const int CellH = 11;
    public const int CellPixels = CellW * CellH;

    // Ordered from densest/brightest core to sparsest outer halo (matches the viral video's $%@#*+: style!)
    public static readonly char[] SpiderCoreChars = { '$', '$', '#', '@', '%', '$', '8', '&', 'W', 'M' };
    public static readonly char[] SpiderMidChars = { '%', '&', '*', '+', '=', 'x', '0', '1', '#', '$', '?', '!' };
    public static readonly char[] SpiderEdgeChars = { '+', '*', ':', ';', '~', '^', '/', '\\', '-', '.', ',' };
    public static readonly char[] GlitchChars = { '$', '%', '#', '@', '&', '!', '?', '/', '\\', '^', '~', '+', '*', '=', '[', ']', '{', '}', '0', '1', ':', ';' };

    // Authentic half-width Matrix Katakana + digital symbols
    public static readonly char[] MatrixRainChars =
        "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ0123456789:・.=*+-<>¦｜$#%".ToCharArray();

    private readonly Dictionary<char, byte[]> _glyphs = new(256);
    private readonly byte[] _emptyGlyph = new byte[CellPixels];

    public GlyphAtlas()
    {
        var charSet = new HashSet<char>();
        for (int c = 33; c <= 126; c++) charSet.Add((char)c);
        foreach (char c in MatrixRainChars) charSet.Add(c);

        using var asciiFont = new Font("Consolas", 9.6f, FontStyle.Bold, GraphicsUnit.Pixel);
        using var jpFont = CreateFallbackFont("MS Gothic", "Yu Gothic", 10.0f, FontStyle.Bold);

        using var bmp = new Bitmap(CellW * 2, CellH * 2, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(bmp);
        g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;

        using var fmt = new StringFormat(StringFormat.GenericTypographic)
        {
            Alignment = StringAlignment.Center,
            LineAlignment = StringAlignment.Center,
            FormatFlags = StringFormatFlags.NoClip | StringFormatFlags.NoWrap
        };

        var drawRect = new RectangleF(0, 0, CellW, CellH);

        foreach (char ch in charSet)
        {
            g.Clear(Color.Black);
            Font font = ch > 127 ? jpFont : asciiFont;
            g.DrawString(ch.ToString(), font, Brushes.White, drawRect, fmt);

            byte[] mask = new byte[CellPixels];
            int idx = 0;
            for (int y = 0; y < CellH; y++)
            {
                for (int x = 0; x < CellW; x++)
                {
                    Color px = bmp.GetPixel(x, y);
                    // Boost contrast slightly so small bold glyphs read super sharp at 1080p
                    int v = Math.Max(px.R, Math.Max(px.G, px.B));
                    v = Math.Min(255, (v * 290) >> 8);
                    mask[idx++] = (byte)v;
                }
            }
            _glyphs[ch] = mask;
        }
    }

    private static Font CreateFallbackFont(string preferred, string fallback, float pxSize, FontStyle style)
    {
        try
        {
            var f = new Font(preferred, pxSize, style, GraphicsUnit.Pixel);
            if (f.Name.Equals(preferred, StringComparison.OrdinalIgnoreCase))
                return f;
            f.Dispose();
        }
        catch { }

        try
        {
            return new Font(fallback, pxSize, style, GraphicsUnit.Pixel);
        }
        catch
        {
            return new Font("Consolas", pxSize, style, GraphicsUnit.Pixel);
        }
    }

    public byte[] GetMask(char ch)
    {
        return _glyphs.TryGetValue(ch, out byte[]? mask) ? mask : _emptyGlyph;
    }
}
