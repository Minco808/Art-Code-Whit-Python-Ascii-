using System.Drawing;
using System.Drawing.Drawing2D;

namespace MatrixSpiderWallpaper;

/// <summary>
/// Manages the Windows System Tray icon and interactive menu for controlling the Matrix ASCII Spider wallpaper.
/// </summary>
internal sealed class TrayController : IDisposable
{
    private readonly AppSettings _settings;
    private readonly SpiderEngine _engine;
    private readonly DesktopWallpaperHost _host;
    private readonly NotifyIcon _notifyIcon;
    private readonly Icon _spiderIcon;

    private readonly ToolStripMenuItem _modeWallpaperItem;
    private readonly ToolStripMenuItem _modeOverlayItem;
    private readonly ToolStripMenuItem _rainToggleItem;
    private readonly ToolStripMenuItem _clickAnywhereItem;
    private readonly ToolStripMenuItem _clickDesktopOnlyItem;
    private readonly ToolStripMenuItem _pauseItem;
    private readonly ToolStripMenuItem _startupItem;
    private readonly ToolStripMenuItem _speedChillItem;
    private readonly ToolStripMenuItem _speedNormalItem;
    private readonly ToolStripMenuItem _speedHyperItem;
    private readonly ToolStripMenuItem _sizeCompactItem;
    private readonly ToolStripMenuItem _sizeNormalItem;
    private readonly ToolStripMenuItem _sizeLargeItem;

    public TrayController(AppSettings settings, SpiderEngine engine, DesktopWallpaperHost host)
    {
        _settings = settings;
        _engine = engine;
        _host = host;

        _spiderIcon = CreateMatrixSpiderIcon();

        var menu = new ContextMenuStrip();
        menu.BackColor = Color.FromArgb(14, 22, 16);
        menu.ForeColor = Color.FromArgb(180, 255, 195);

        var header = new ToolStripMenuItem("MATRIX ASCII SPIDER") { Enabled = false };
        menu.Items.Add(header);
        menu.Items.Add(new ToolStripSeparator());

        // Display Mode
        _modeWallpaperItem = new ToolStripMenuItem("Desktop Wallpaper Mode (Behind Icons)");
        _modeWallpaperItem.Click += (_, _) => SetMode(DisplayMode.DesktopWallpaper);

        _modeOverlayItem = new ToolStripMenuItem("Transparent Overlay Mode (Above Windows)");
        _modeOverlayItem.Click += (_, _) => SetMode(DisplayMode.TransparentOverlay);

        menu.Items.Add(_modeWallpaperItem);
        menu.Items.Add(_modeOverlayItem);
        menu.Items.Add(new ToolStripSeparator());

        // Web Shooting Click Scope
        _clickAnywhereItem = new ToolStripMenuItem("Shoot Web: Click Anywhere");
        _clickAnywhereItem.Click += (_, _) => SetClickScope(WebClickScope.Anywhere);

        _clickDesktopOnlyItem = new ToolStripMenuItem("Shoot Web: Desktop Clicks Only");
        _clickDesktopOnlyItem.Click += (_, _) => SetClickScope(WebClickScope.DesktopOnly);

        var clearWebsItem = new ToolStripMenuItem("Clear All Webs");
        clearWebsItem.Click += (_, _) => _engine.ClearWebs();

        menu.Items.Add(_clickAnywhereItem);
        menu.Items.Add(_clickDesktopOnlyItem);
        menu.Items.Add(clearWebsItem);
        menu.Items.Add(new ToolStripSeparator());

        // Matrix Digital Rain Toggle
        _rainToggleItem = new ToolStripMenuItem("Matrix Digital Rain Background");
        _rainToggleItem.Click += (_, _) =>
        {
            _settings.MatrixRainEnabled = !_settings.MatrixRainEnabled;
            _settings.Save();
            SyncMenuChecks();
        };
        menu.Items.Add(_rainToggleItem);

        // Speed submenu
        var speedMenu = new ToolStripMenuItem("Spider Speed");
        _speedChillItem = new ToolStripMenuItem("Chill (0.7x)");
        _speedChillItem.Click += (_, _) => SetSpeed(0.7f);
        _speedNormalItem = new ToolStripMenuItem("Normal (1.0x)");
        _speedNormalItem.Click += (_, _) => SetSpeed(1.0f);
        _speedHyperItem = new ToolStripMenuItem("Hyper (1.45x)");
        _speedHyperItem.Click += (_, _) => SetSpeed(1.45f);
        speedMenu.DropDownItems.AddRange(new ToolStripItem[] { _speedChillItem, _speedNormalItem, _speedHyperItem });
        menu.Items.Add(speedMenu);

        // Size submenu
        var sizeMenu = new ToolStripMenuItem("Spider Size");
        _sizeCompactItem = new ToolStripMenuItem("Compact (0.8x)");
        _sizeCompactItem.Click += (_, _) => SetScale(0.8f);
        _sizeNormalItem = new ToolStripMenuItem("Normal (1.0x)");
        _sizeNormalItem.Click += (_, _) => SetScale(1.0f);
        _sizeLargeItem = new ToolStripMenuItem("Large (1.25x)");
        _sizeLargeItem.Click += (_, _) => SetScale(1.25f);
        sizeMenu.DropDownItems.AddRange(new ToolStripItem[] { _sizeCompactItem, _sizeNormalItem, _sizeLargeItem });
        menu.Items.Add(sizeMenu);

        menu.Items.Add(new ToolStripSeparator());

        _pauseItem = new ToolStripMenuItem("Pause Animation");
        _pauseItem.Click += (_, _) =>
        {
            _settings.Paused = !_settings.Paused;
            SyncMenuChecks();
        };

        _startupItem = new ToolStripMenuItem("Start with Windows");
        _startupItem.Click += (_, _) =>
        {
            bool next = !AppSettings.IsStartupEnabled();
            AppSettings.SetStartupEnabled(next);
            SyncMenuChecks();
        };

        var exitItem = new ToolStripMenuItem("Exit (Restore Wallpaper)");
        exitItem.Click += (_, _) =>
        {
            if (_notifyIcon is not null) _notifyIcon.Visible = false;
            _host.ShutdownCleanly();
            Application.Exit();
        };

        menu.Items.Add(_pauseItem);
        menu.Items.Add(_startupItem);
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(exitItem);

        _notifyIcon = new NotifyIcon
        {
            Icon = _spiderIcon,
            Text = "Matrix ASCII Spider Wallpaper",
            ContextMenuStrip = menu,
            Visible = true
        };

        SyncMenuChecks();
    }

    public void ShowStartupNotification()
    {
        _notifyIcon.ShowBalloonTip(
            3000,
            "Matrix ASCII Spider Active",
            "Move mouse to guide the spider • Left-click to shoot Matrix webs • Right-click tray icon for options.",
            ToolTipIcon.None);
    }

    private void SetMode(DisplayMode mode)
    {
        if (_settings.Mode == mode) return;
        _settings.Mode = mode;
        _settings.Save();
        _host.ApplyDisplayMode();
        SyncMenuChecks();
    }

    private void SetClickScope(WebClickScope scope)
    {
        _settings.ClickScope = scope;
        _settings.Save();
        SyncMenuChecks();
    }

    private void SetSpeed(float speed)
    {
        _settings.SpiderSpeed = speed;
        _settings.Save();
        SyncMenuChecks();
    }

    private void SetScale(float scale)
    {
        _settings.SpiderScale = scale;
        _settings.Save();
        SyncMenuChecks();
    }

    private void SyncMenuChecks()
    {
        _modeWallpaperItem.Checked = _settings.Mode == DisplayMode.DesktopWallpaper;
        _modeOverlayItem.Checked = _settings.Mode == DisplayMode.TransparentOverlay;
        _rainToggleItem.Checked = _settings.MatrixRainEnabled;
        _clickAnywhereItem.Checked = _settings.ClickScope == WebClickScope.Anywhere;
        _clickDesktopOnlyItem.Checked = _settings.ClickScope == WebClickScope.DesktopOnly;
        _pauseItem.Checked = _settings.Paused;
        _startupItem.Checked = AppSettings.IsStartupEnabled();

        _speedChillItem.Checked = MathF.Abs(_settings.SpiderSpeed - 0.7f) < 0.05f;
        _speedNormalItem.Checked = MathF.Abs(_settings.SpiderSpeed - 1.0f) < 0.05f;
        _speedHyperItem.Checked = MathF.Abs(_settings.SpiderSpeed - 1.45f) < 0.05f;

        _sizeCompactItem.Checked = MathF.Abs(_settings.SpiderScale - 0.8f) < 0.05f;
        _sizeNormalItem.Checked = MathF.Abs(_settings.SpiderScale - 1.0f) < 0.05f;
        _sizeLargeItem.Checked = MathF.Abs(_settings.SpiderScale - 1.25f) < 0.05f;
    }

    private static Icon CreateMatrixSpiderIcon()
    {
        using var bmp = new Bitmap(32, 32);
        using var g = Graphics.FromImage(bmp);
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Color.FromArgb(4, 14, 7));

        using var borderPen = new Pen(Color.FromArgb(0, 210, 65), 1.5f);
        g.DrawRectangle(borderPen, 1, 1, 29, 29);

        using var legPen = new Pen(Color.FromArgb(0, 255, 75), 1.8f);
        // 4 left & 4 right arachnid legs
        g.DrawLines(legPen, new[] { new PointF(14, 13), new PointF(8, 7), new PointF(4, 10) });
        g.DrawLines(legPen, new[] { new PointF(14, 15), new PointF(6, 13), new PointF(3, 17) });
        g.DrawLines(legPen, new[] { new PointF(14, 17), new PointF(7, 19), new PointF(4, 24) });
        g.DrawLines(legPen, new[] { new PointF(14, 19), new PointF(9, 24), new PointF(7, 28) });

        g.DrawLines(legPen, new[] { new PointF(18, 13), new PointF(24, 7), new PointF(28, 10) });
        g.DrawLines(legPen, new[] { new PointF(18, 15), new PointF(26, 13), new PointF(29, 17) });
        g.DrawLines(legPen, new[] { new PointF(18, 17), new PointF(25, 19), new PointF(28, 24) });
        g.DrawLines(legPen, new[] { new PointF(18, 19), new PointF(23, 24), new PointF(25, 28) });

        // Spider abdomen & cephalothorax
        using var bodyBrush = new SolidBrush(Color.FromArgb(140, 255, 170));
        g.FillEllipse(bodyBrush, 11.5f, 16f, 9f, 10f);
        g.FillEllipse(bodyBrush, 12.5f, 10f, 7f, 7f);

        // Glowing white eyes
        g.FillEllipse(Brushes.White, 14f, 11f, 1.8f, 1.8f);
        g.FillEllipse(Brushes.White, 16.5f, 11f, 1.8f, 1.8f);

        IntPtr hIcon = bmp.GetHicon();
        return Icon.FromHandle(hIcon);
    }

    public void Dispose()
    {
        _notifyIcon.Visible = false;
        _notifyIcon.Dispose();
        _spiderIcon.Dispose();
    }
}
