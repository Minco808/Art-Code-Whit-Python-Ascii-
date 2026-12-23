using System.Diagnostics;

namespace MatrixSpiderWallpaper;

internal static class Program
{
    private const string MutexName = @"Global\MatrixSpiderWallpaper_SingleInstance_v1";

    [STAThread]
    private static int Main(string[] args)
    {
        NativeMethods.SetProcessDpiAwarenessContext(NativeMethods.DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        ApplicationConfiguration.Initialize();

        // Diagnostic snapshot mode for visual QA: --snapshot <outDir>
        if (args.Length >= 2 && args[0].Equals("--snapshot", StringComparison.OrdinalIgnoreCase))
        {
            RunSnapshotVerification(args[1]);
            return 0;
        }

        // Diagnostic live attachment probe: --probe-wallpaper <outLogPath>
        if (args.Length >= 2 && args[0].Equals("--probe-wallpaper", StringComparison.OrdinalIgnoreCase))
        {
            RunWallpaperProbe(args[1]);
            return 0;
        }

        using var singleInstance = new Mutex(initiallyOwned: true, MutexName, out bool createdNew);
        if (!createdNew)
        {
            // Already running in tray
            return 0;
        }

        var settings = AppSettings.Load();
        if (args.Any(a => a.Equals("--overlay", StringComparison.OrdinalIgnoreCase)))
        {
            settings.Mode = DisplayMode.TransparentOverlay;
        }
        else if (args.Any(a => a.Equals("--wallpaper", StringComparison.OrdinalIgnoreCase)))
        {
            settings.Mode = DisplayMode.DesktopWallpaper;
        }

        int width = Math.Max(320, NativeMethods.GetSystemMetrics(NativeMethods.SM_CXVIRTUALSCREEN));
        int height = Math.Max(240, NativeMethods.GetSystemMetrics(NativeMethods.SM_CYVIRTUALSCREEN));

        var atlas = new GlyphAtlas();
        var engine = new SpiderEngine(width, height, settings.SpiderScale);
        using var renderer = new MatrixRenderer(atlas, width, height);
        using var host = new DesktopWallpaperHost(settings, engine, renderer);
        using var tray = new TrayController(settings, engine, host);

        Application.ApplicationExit += (_, _) => host.ShutdownCleanly();
        AppDomain.CurrentDomain.ProcessExit += (_, _) => host.ShutdownCleanly();

        host.StartHost();
        tray.ShowStartupNotification();

        Application.Run();
        return 0;
    }

    private static void RunSnapshotVerification(string outDir)
    {
        Directory.CreateDirectory(outDir);
        const int w = 1920;
        const int h = 1080;

        var settings = new AppSettings
        {
            Mode = DisplayMode.DesktopWallpaper,
            MatrixRainEnabled = true,
            SpiderScale = 1.0f,
            SpiderSpeed = 1.0f
        };

        var atlas = new GlyphAtlas();
        var engine = new SpiderEngine(w, h, settings.SpiderScale);
        using var renderer = new MatrixRenderer(atlas, w, h);

        // Warm up simulation with cursor moving diagonally across desktop
        engine.SetMousePosition(1280, 420);
        for (int f = 0; f < 95; f++)
        {
            engine.Update(1f / 60f, settings);
        }

        var sw = Stopwatch.StartNew();
        renderer.Render(engine, settings, transparentBackground: false);
        sw.Stop();
        renderer.SavePng(Path.Combine(outDir, "snap_01_prowl.png"));

        // Shoot first web toward top-right & advance until bloomed!
        engine.ShootWeb(1420, 310);
        for (int f = 0; f < 10; f++) engine.Update(1f / 60f, settings);
        renderer.Render(engine, settings, transparentBackground: false);
        renderer.SavePng(Path.Combine(outDir, "snap_02_web_shooting.png"));

        // Advance so first web blooms, move mouse, shoot 2 more connected webs!
        for (int f = 0; f < 22; f++) engine.Update(1f / 60f, settings);
        engine.SetMousePosition(620, 620);
        engine.ShootWeb(1150, 220);
        for (int f = 0; f < 26; f++) engine.Update(1f / 60f, settings);
        engine.ShootWeb(560, 650);
        for (int f = 0; f < 18; f++) engine.Update(1f / 60f, settings);

        var sw2 = Stopwatch.StartNew();
        renderer.Render(engine, settings, transparentBackground: false);
        sw2.Stop();
        renderer.SavePng(Path.Combine(outDir, "snap_03_webs_bloomed.png"));

        File.WriteAllText(
            Path.Combine(outDir, "perf.txt"),
            $"Frame1={sw.Elapsed.TotalMilliseconds:F2}ms | Frame3(3 webs)={sw2.Elapsed.TotalMilliseconds:F2}ms | ActiveWebs={engine.ActiveWebs.Count} | ActiveShots={engine.ActiveShots.Count}");
    }

    private static void RunWallpaperProbe(string logPath)
    {
        var settings = new AppSettings { Mode = DisplayMode.DesktopWallpaper };
        int width = Math.Max(320, NativeMethods.GetSystemMetrics(NativeMethods.SM_CXVIRTUALSCREEN));
        int height = Math.Max(240, NativeMethods.GetSystemMetrics(NativeMethods.SM_CYVIRTUALSCREEN));

        var atlas = new GlyphAtlas();
        var engine = new SpiderEngine(width, height, settings.SpiderScale);
        using var renderer = new MatrixRenderer(atlas, width, height);
        using var host = new DesktopWallpaperHost(settings, engine, renderer);

        host.StartHost();
        Application.DoEvents();

        IntPtr parent = NativeMethods.GetParent(host.Handle);
        bool visible = NativeMethods.IsWindowVisible(host.Handle);
        NativeMethods.GetWindowRect(host.Handle, out var rect);
        IntPtr progman = NativeMethods.FindWindow("Progman", null);

        var lines = new List<string>
        {
            $"Summary: {host.AttachmentSummary}",
            $"Handle: 0x{host.Handle.ToInt64():X}",
            $"Parent: 0x{parent.ToInt64():X} ({NativeMethods.GetWindowClassName(parent)})",
            $"Visible: {visible}",
            $"WindowRect: L={rect.Left} T={rect.Top} R={rect.Right} B={rect.Bottom} ({rect.Width}x{rect.Height})",
            "Progman Z-order children (top to bottom):"
        };

        IntPtr child = NativeMethods.FindWindowEx(progman, IntPtr.Zero, null, null);
        int idx = 0;
        while (child != IntPtr.Zero && idx < 15)
        {
            string tag = child == host.Handle ? " <--- OUR WALLPAPER WINDOW" : "";
            lines.Add($"  [{idx}] 0x{child.ToInt64():X} class='{NativeMethods.GetWindowClassName(child)}' vis={NativeMethods.IsWindowVisible(child)}{tag}");
            child = NativeMethods.FindWindowEx(progman, child, null, null);
            idx++;
        }

        File.WriteAllLines(logPath, lines);
        host.ShutdownCleanly();
    }
}
