using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace MatrixSpiderWallpaper;

/// <summary>
/// Hosts the borderless full-desktop canvas window, embeds it behind desktop icons on
/// Windows 11 24H2+ (Build 26100/28000 raised Progman desktop) as well as legacy Win10/11 WorkerW,
/// supports transparent topmost Overlay Mode, and captures zero-lag global mouse clicks via Raw Input.
/// </summary>
internal sealed class DesktopWallpaperHost : Form
{
    private readonly AppSettings _settings;
    private readonly SpiderEngine _engine;
    private readonly MatrixRenderer _renderer;
    private readonly RawMouseInputWindow _rawInput;
    private readonly ConcurrentQueue<NativeMethods.POINT> _pendingClicks = new();
    private readonly uint _taskbarCreatedMsg;

    private IntPtr _desktopParent = IntPtr.Zero;
    private IntPtr _progmanHwnd = IntPtr.Zero;
    private IntPtr _defViewHwnd = IntPtr.Zero;
    private IntPtr _workerWHwnd = IntPtr.Zero;
    private bool _isRaisedDesktop24H2;
    private int _virtualLeft;
    private int _virtualTop;

    private readonly System.Windows.Forms.Timer _frameTimer;
    private readonly System.Windows.Forms.Timer _watchdogTimer;
    private readonly Stopwatch _clock = new();
    private double _lastTimeSec;
    private bool _isShuttingDown;

    public string AttachmentSummary { get; private set; } = "Uninitialized";

    public DesktopWallpaperHost(AppSettings settings, SpiderEngine engine, MatrixRenderer renderer)
    {
        _settings = settings;
        _engine = engine;
        _renderer = renderer;
        _taskbarCreatedMsg = NativeMethods.RegisterWindowMessage("TaskbarCreated");

        FormBorderStyle = FormBorderStyle.None;
        ShowInTaskbar = false;
        StartPosition = FormStartPosition.Manual;
        BackColor = Color.Black;
        SetStyle(ControlStyles.Opaque | ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint, true);

        _rawInput = new RawMouseInputWindow(OnRawLeftClick);

        _frameTimer = new System.Windows.Forms.Timer { Interval = 15 }; // ~60 FPS with timeBeginPeriod(1)
        _frameTimer.Tick += (_, _) => OnFrameTick();

        _watchdogTimer = new System.Windows.Forms.Timer { Interval = 2500 };
        _watchdogTimer.Tick += (_, _) => EnsureDesktopAttachment();
    }

    protected override bool ShowWithoutActivation => true;

    protected override CreateParams CreateParams
    {
        get
        {
            var cp = base.CreateParams;
            cp.ExStyle |= (int)(
                NativeMethods.WS_EX_TOOLWINDOW |
                NativeMethods.WS_EX_NOACTIVATE |
                NativeMethods.WS_EX_TRANSPARENT |
                NativeMethods.WS_EX_LAYERED);
            cp.ExStyle &= ~(int)NativeMethods.WS_EX_APPWINDOW;
            return cp;
        }
    }

    public void StartHost()
    {
        NativeMethods.timeBeginPeriod(1);
        CreateHandle();
        ApplyDisplayMode();
        _clock.Restart();
        _lastTimeSec = 0;
        _frameTimer.Start();
        _watchdogTimer.Start();
    }

    public void ApplyDisplayMode()
    {
        if (!IsHandleCreated) CreateHandle();

        _virtualLeft = NativeMethods.GetSystemMetrics(NativeMethods.SM_XVIRTUALSCREEN);
        _virtualTop = NativeMethods.GetSystemMetrics(NativeMethods.SM_YVIRTUALSCREEN);
        int width = Math.Max(320, NativeMethods.GetSystemMetrics(NativeMethods.SM_CXVIRTUALSCREEN));
        int height = Math.Max(240, NativeMethods.GetSystemMetrics(NativeMethods.SM_CYVIRTUALSCREEN));

        _renderer.Resize(width, height);
        _engine.Resize(width, height, resetSpider: false);

        if (_settings.Mode == DisplayMode.DesktopWallpaper)
        {
            AttachToDesktopWallpaper(width, height);
        }
        else
        {
            AttachAsTransparentOverlay(_virtualLeft, _virtualTop, width, height);
        }

        // Immediately paint first frame so there is never a black/empty flash
        RenderAndPresent(force: true);
    }

    private void AttachToDesktopWallpaper(int width, int height)
    {
        _progmanHwnd = NativeMethods.FindWindow("Progman", null);
        if (_progmanHwnd == IntPtr.Zero)
        {
            AttachmentSummary = "Fallback: Progman not found";
            AttachAsTransparentOverlay(_virtualLeft, _virtualTop, width, height);
            return;
        }

        // Trigger Windows desktop split / raised desktop layers
        NativeMethods.SendMessageTimeout(
            _progmanHwnd, NativeMethods.WM_SPAWN_WORKER, new IntPtr(0xD), new IntPtr(0x1),
            NativeMethods.SMTO_NORMAL, 1000, out _);

        _defViewHwnd = NativeMethods.FindWindowEx(_progmanHwnd, IntPtr.Zero, "SHELLDLL_DefView", null);
        IntPtr progmanWorkerW = NativeMethods.FindWindowEx(_progmanHwnd, IntPtr.Zero, "WorkerW", null);

        if (_defViewHwnd != IntPtr.Zero && progmanWorkerW != IntPtr.Zero)
        {
            // Windows 11 24H2+ / Build 26100+ / 28000 Raised Desktop architecture:
            // Progman (WS_EX_NOREDIRECTIONBITMAP)
            //   -> SHELLDLL_DefView (WS_EX_LAYERED, desktop icons)
            //   -> [OUR LAYERED CHILD WINDOW]
            //   -> WorkerW (static system wallpaper)
            _isRaisedDesktop24H2 = true;
            _desktopParent = _progmanHwnd;
            _workerWHwnd = progmanWorkerW;

            // Convert cleanly to a layered child window under Progman
            uint style = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_STYLE).ToInt64();
            style &= ~NativeMethods.WS_POPUP;
            style |= NativeMethods.WS_CHILD | NativeMethods.WS_VISIBLE | NativeMethods.WS_CLIPSIBLINGS | NativeMethods.WS_CLIPCHILDREN;
            NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_STYLE, new IntPtr(unchecked((int)style)));

            uint exStyle = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE).ToInt64();
            exStyle &= ~NativeMethods.WS_EX_TOPMOST;
            exStyle |= NativeMethods.WS_EX_LAYERED | NativeMethods.WS_EX_TOOLWINDOW | NativeMethods.WS_EX_NOACTIVATE | NativeMethods.WS_EX_TRANSPARENT;
            NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE, new IntPtr(unchecked((int)exStyle)));

            // Must call SetLayeredWindowAttributes(alpha=255) so DWM gives this child its own composition surface
            NativeMethods.SetLayeredWindowAttributes(Handle, 0, 255, NativeMethods.LWA_ALPHA);

            NativeMethods.SetParent(Handle, _progmanHwnd);

            // Size to Progman's client rect (covers entire virtual desktop)
            int targetW = width;
            int targetH = height;
            if (NativeMethods.GetClientRect(_progmanHwnd, out var rect) && rect.Width > 0 && rect.Height > 0)
            {
                targetW = rect.Width;
                targetH = rect.Height;
                _renderer.Resize(targetW, targetH);
                _engine.Resize(targetW, targetH, resetSpider: false);
            }

            // Place strictly BEHIND SHELLDLL_DefView (so desktop icons render ON TOP) and ABOVE WorkerW!
            NativeMethods.SetWindowPos(
                Handle, _defViewHwnd, 0, 0, targetW, targetH,
                NativeMethods.SWP_NOACTIVATE | NativeMethods.SWP_SHOWWINDOW | NativeMethods.SWP_FRAMECHANGED);

            AttachmentSummary = $"Win11 24H2+ Raised Desktop (Parent=Progman 0x{_progmanHwnd.ToInt64():X}, Behind=SHELLDLL_DefView 0x{_defViewHwnd.ToInt64():X}, Size={targetW}x{targetH})";
            return;
        }

        // Legacy Windows 10 / Windows 11 < 24H2 WorkerW architecture
        _isRaisedDesktop24H2 = false;
        NativeMethods.SendMessageTimeout(
            _progmanHwnd, NativeMethods.WM_SPAWN_WORKER, IntPtr.Zero, IntPtr.Zero,
            NativeMethods.SMTO_NORMAL, 1000, out _);

        IntPtr legacyWorkerW = IntPtr.Zero;
        NativeMethods.EnumWindows((topHandle, _) =>
        {
            IntPtr def = NativeMethods.FindWindowEx(topHandle, IntPtr.Zero, "SHELLDLL_DefView", null);
            if (def != IntPtr.Zero)
            {
                _defViewHwnd = def;
                legacyWorkerW = NativeMethods.FindWindowEx(IntPtr.Zero, topHandle, "WorkerW", null);
                return false;
            }
            return true;
        }, IntPtr.Zero);

        if (legacyWorkerW == IntPtr.Zero)
        {
            legacyWorkerW = _progmanHwnd;
        }

        _desktopParent = legacyWorkerW;
        _workerWHwnd = legacyWorkerW;

        uint lStyle = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_STYLE).ToInt64();
        lStyle &= ~NativeMethods.WS_POPUP;
        lStyle |= NativeMethods.WS_CHILD | NativeMethods.WS_VISIBLE;
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_STYLE, new IntPtr(unchecked((int)lStyle)));

        uint lEx = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE).ToInt64();
        lEx &= ~(NativeMethods.WS_EX_TOPMOST | NativeMethods.WS_EX_LAYERED);
        lEx |= NativeMethods.WS_EX_TOOLWINDOW | NativeMethods.WS_EX_NOACTIVATE | NativeMethods.WS_EX_TRANSPARENT;
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE, new IntPtr(unchecked((int)lEx)));

        NativeMethods.SetParent(Handle, legacyWorkerW);
        NativeMethods.SetWindowPos(
            Handle, IntPtr.Zero, 0, 0, width, height,
            NativeMethods.SWP_NOZORDER | NativeMethods.SWP_NOACTIVATE | NativeMethods.SWP_SHOWWINDOW | NativeMethods.SWP_FRAMECHANGED);

        AttachmentSummary = $"Legacy WorkerW (Parent=0x{legacyWorkerW.ToInt64():X}, Size={width}x{height})";
    }

    private void AttachAsTransparentOverlay(int x, int y, int width, int height)
    {
        // Detach cleanly from desktop parent if previously embedded
        if (_desktopParent != IntPtr.Zero)
        {
            NativeMethods.SetParent(Handle, IntPtr.Zero);
            RefreshDesktopShell();
            _desktopParent = IntPtr.Zero;
        }

        uint style = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_STYLE).ToInt64();
        style &= ~NativeMethods.WS_CHILD;
        style |= NativeMethods.WS_POPUP | NativeMethods.WS_VISIBLE;
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_STYLE, new IntPtr(unchecked((int)style)));

        uint exStyle = (uint)NativeMethods.GetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE).ToInt64();
        exStyle |= NativeMethods.WS_EX_LAYERED | NativeMethods.WS_EX_TRANSPARENT | NativeMethods.WS_EX_TOPMOST | NativeMethods.WS_EX_TOOLWINDOW | NativeMethods.WS_EX_NOACTIVATE;
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE, new IntPtr(unchecked((int)exStyle)));

        // Reset layered mode cleanly so UpdateLayeredWindow works after SetLayeredWindowAttributes
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE, new IntPtr(unchecked((int)(exStyle & ~NativeMethods.WS_EX_LAYERED))));
        NativeMethods.SetWindowLongPtr(Handle, NativeMethods.GWL_EXSTYLE, new IntPtr(unchecked((int)exStyle)));

        NativeMethods.SetWindowPos(
            Handle, NativeMethods.HWND_TOPMOST, x, y, width, height,
            NativeMethods.SWP_NOACTIVATE | NativeMethods.SWP_SHOWWINDOW | NativeMethods.SWP_FRAMECHANGED);

        AttachmentSummary = $"Transparent Topmost Overlay ({x},{y} {width}x{height})";
    }

    private void EnsureDesktopAttachment()
    {
        if (_isShuttingDown || _settings.Mode != DisplayMode.DesktopWallpaper) return;

        IntPtr curParent = NativeMethods.GetParent(Handle);
        if (_desktopParent == IntPtr.Zero || !NativeMethods.IsWindow(_desktopParent) || curParent != _desktopParent)
        {
            ApplyDisplayMode();
            return;
        }

        // On Win11 24H2+, ensure we stay strictly behind SHELLDLL_DefView if explorer refreshed Z-order
        if (_isRaisedDesktop24H2 && _defViewHwnd != IntPtr.Zero && NativeMethods.IsWindow(_defViewHwnd))
        {
            NativeMethods.SetWindowPos(
                Handle, _defViewHwnd, 0, 0, _renderer.Width, _renderer.Height,
                NativeMethods.SWP_NOMOVE | NativeMethods.SWP_NOSIZE | NativeMethods.SWP_NOACTIVATE);
        }
    }

    private void OnRawLeftClick(NativeMethods.POINT screenPt)
    {
        if (_settings.Paused || _isShuttingDown) return;

        if (_settings.ClickScope == WebClickScope.DesktopOnly)
        {
            if (!IsPointOnDesktop(screenPt)) return;
        }

        _pendingClicks.Enqueue(screenPt);
    }

    private bool IsPointOnDesktop(NativeMethods.POINT pt)
    {
        IntPtr h = NativeMethods.WindowFromPoint(pt);
        if (h == IntPtr.Zero || h == Handle) return true;
        string cls = NativeMethods.GetWindowClassName(h);
        return cls is "SysListView32" or "SHELLDLL_DefView" or "Progman" or "WorkerW";
    }

    private void OnFrameTick()
    {
        if (_isShuttingDown) return;

        double now = _clock.Elapsed.TotalSeconds;
        float dt = (float)(now - _lastTimeSec);
        _lastTimeSec = now;

        if (_settings.Paused) return;

        // 1. Poll exact cursor coordinates mapped to canvas coordinates
        if (NativeMethods.GetCursorPos(out var cursorPt))
        {
            var canvasPt = ScreenToCanvas(cursorPt);
            _engine.SetMousePosition(canvasPt.X, canvasPt.Y);
        }

        // 2. Process all queued left-clicks (shoot ASCII Matrix webs!)
        int shotCap = 0;
        while (_pendingClicks.TryDequeue(out var clickScreenPt) && shotCap < 4)
        {
            var clickCanvas = ScreenToCanvas(clickScreenPt);
            _engine.ShootWeb(clickCanvas.X, clickCanvas.Y);
            shotCap++;
        }

        // 3. Step simulation
        _engine.Update(dt, _settings);

        // 4. Render & present to desktop wallpaper or transparent overlay
        RenderAndPresent(force: false);
    }

    private NativeMethods.POINT ScreenToCanvas(NativeMethods.POINT screenPt)
    {
        if (_settings.Mode == DisplayMode.DesktopWallpaper && _desktopParent != IntPtr.Zero)
        {
            var pt = screenPt;
            if (NativeMethods.ScreenToClient(_desktopParent, ref pt))
                return pt;
        }

        return new NativeMethods.POINT
        {
            X = screenPt.X - _virtualLeft,
            Y = screenPt.Y - _virtualTop
        };
    }

    private void RenderAndPresent(bool force)
    {
        bool transparentBg = _settings.Mode == DisplayMode.TransparentOverlay;
        _renderer.Render(_engine, _settings, transparentBackground: transparentBg);
        PresentCurrentBuffer();
    }

    private void PresentCurrentBuffer()
    {
        if (!IsHandleCreated || _renderer.MemoryDC == IntPtr.Zero) return;

        if (_settings.Mode == DisplayMode.TransparentOverlay)
        {
            IntPtr screenDc = NativeMethods.GetDC(IntPtr.Zero);
            try
            {
                var dstPos = new NativeMethods.POINT { X = _virtualLeft, Y = _virtualTop };
                var size = new NativeMethods.SIZE { cx = _renderer.Width, cy = _renderer.Height };
                var srcPos = new NativeMethods.POINT { X = 0, Y = 0 };
                var blend = new NativeMethods.BLENDFUNCTION
                {
                    BlendOp = NativeMethods.AC_SRC_OVER,
                    BlendFlags = 0,
                    SourceConstantAlpha = 255,
                    AlphaFormat = NativeMethods.AC_SRC_ALPHA
                };
                NativeMethods.UpdateLayeredWindow(
                    Handle, screenDc, ref dstPos, ref size,
                    _renderer.MemoryDC, ref srcPos, 0, ref blend, NativeMethods.ULW_ALPHA);
            }
            finally
            {
                NativeMethods.ReleaseDC(IntPtr.Zero, screenDc);
            }
        }
        else
        {
            IntPtr winDc = NativeMethods.GetDC(Handle);
            if (winDc != IntPtr.Zero)
            {
                try
                {
                    NativeMethods.BitBlt(
                        winDc, 0, 0, _renderer.Width, _renderer.Height,
                        _renderer.MemoryDC, 0, 0, NativeMethods.SRCCOPY);
                }
                finally
                {
                    NativeMethods.ReleaseDC(Handle, winDc);
                }
            }
        }
    }

    protected override void WndProc(ref Message m)
    {
        if (m.Msg == NativeMethods.WM_ERASEBKGND)
        {
            m.Result = new IntPtr(1);
            return;
        }

        if (m.Msg == NativeMethods.WM_NCHITTEST)
        {
            m.Result = new IntPtr(NativeMethods.HTTRANSPARENT);
            return;
        }

        if (m.Msg == NativeMethods.WM_DISPLAYCHANGE || m.Msg == NativeMethods.WM_DPICHANGED || m.Msg == (int)_taskbarCreatedMsg)
        {
            BeginInvoke(ApplyDisplayMode);
        }

        base.WndProc(ref m);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        if (_settings.Mode == DisplayMode.DesktopWallpaper && _renderer.MemoryDC != IntPtr.Zero)
        {
            IntPtr hdc = e.Graphics.GetHdc();
            try
            {
                NativeMethods.BitBlt(
                    hdc, 0, 0, _renderer.Width, _renderer.Height,
                    _renderer.MemoryDC, 0, 0, NativeMethods.SRCCOPY);
            }
            finally
            {
                e.Graphics.ReleaseHdc(hdc);
            }
        }
    }

    public void ShutdownCleanly()
    {
        if (_isShuttingDown) return;
        _isShuttingDown = true;

        _frameTimer.Stop();
        _watchdogTimer.Stop();
        _rawInput.Dispose();

        if (IsHandleCreated)
        {
            NativeMethods.ShowWindow(Handle, 0); // SW_HIDE
            if (_desktopParent != IntPtr.Zero)
            {
                NativeMethods.SetParent(Handle, IntPtr.Zero);
                RefreshDesktopShell();
                _desktopParent = IntPtr.Zero;
            }
        }

        NativeMethods.timeEndPeriod(1);
        Close();
    }

    private void RefreshDesktopShell()
    {
        const uint flags = NativeMethods.RDW_INVALIDATE | NativeMethods.RDW_ERASE | NativeMethods.RDW_ALLCHILDREN | NativeMethods.RDW_UPDATENOW;
        if (_progmanHwnd != IntPtr.Zero && NativeMethods.IsWindow(_progmanHwnd))
            NativeMethods.RedrawWindow(_progmanHwnd, IntPtr.Zero, IntPtr.Zero, flags);
        if (_workerWHwnd != IntPtr.Zero && NativeMethods.IsWindow(_workerWHwnd))
            NativeMethods.RedrawWindow(_workerWHwnd, IntPtr.Zero, IntPtr.Zero, flags);
        if (_defViewHwnd != IntPtr.Zero && NativeMethods.IsWindow(_defViewHwnd))
            NativeMethods.RedrawWindow(_defViewHwnd, IntPtr.Zero, IntPtr.Zero, flags);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _frameTimer.Dispose();
            _watchdogTimer.Dispose();
            _rawInput.Dispose();
        }
        base.Dispose(disposing);
    }

    /// <summary>
    /// Lightweight hidden message-only window registered for Windows Raw Input mouse events
    /// (RIDEV_INPUTSINK) so left-clicks are detected globally with zero cursor latency or hook overhead.
    /// </summary>
    private sealed class RawMouseInputWindow : NativeWindow, IDisposable
    {
        private readonly Action<NativeMethods.POINT> _onLeftClick;

        public RawMouseInputWindow(Action<NativeMethods.POINT> onLeftClick)
        {
            _onLeftClick = onLeftClick;
            var cp = new CreateParams
            {
                Parent = NativeMethods.HWND_MESSAGE,
                Caption = "MatrixSpiderRawMouseSink"
            };
            CreateHandle(cp);

            var rid = new[]
            {
                new NativeMethods.RAWINPUTDEVICE
                {
                    usUsagePage = 0x01, // Generic Desktop Controls
                    usUsage = 0x02,     // Mouse
                    dwFlags = NativeMethods.RIDEV_INPUTSINK,
                    hwndTarget = Handle
                }
            };
            NativeMethods.RegisterRawInputDevices(rid, 1, (uint)Marshal.SizeOf<NativeMethods.RAWINPUTDEVICE>());
        }

        protected override void WndProc(ref Message m)
        {
            if (m.Msg == NativeMethods.WM_INPUT)
            {
                ProcessRawInput(m.LParam);
            }
            base.WndProc(ref m);
        }

        private void ProcessRawInput(IntPtr hRawInput)
        {
            uint headerSize = (uint)Marshal.SizeOf<NativeMethods.RAWINPUTHEADER>();
            uint size = 0;
            if (NativeMethods.GetRawInputData(hRawInput, NativeMethods.RID_INPUT, IntPtr.Zero, ref size, headerSize) != 0 || size == 0)
                return;

            IntPtr buffer = Marshal.AllocHGlobal((int)size);
            try
            {
                if (NativeMethods.GetRawInputData(hRawInput, NativeMethods.RID_INPUT, buffer, ref size, headerSize) == size)
                {
                    var raw = Marshal.PtrToStructure<NativeMethods.RAWINPUT>(buffer);
                    if (raw.header.dwType == NativeMethods.RIM_TYPEMOUSE &&
                        (raw.mouse.usButtonFlags & NativeMethods.RI_MOUSE_LEFT_BUTTON_DOWN) != 0)
                    {
                        if (NativeMethods.GetCursorPos(out var pt))
                        {
                            _onLeftClick(pt);
                        }
                    }
                }
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        public void Dispose()
        {
            if (Handle != IntPtr.Zero)
            {
                DestroyHandle();
            }
        }
    }
}
