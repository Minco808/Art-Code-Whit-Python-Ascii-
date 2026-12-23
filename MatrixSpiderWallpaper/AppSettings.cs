using System.Text.Json;
using Microsoft.Win32;

namespace MatrixSpiderWallpaper;

public enum DisplayMode
{
    DesktopWallpaper = 0,
    TransparentOverlay = 1
}

public enum WebClickScope
{
    Anywhere = 0,
    DesktopOnly = 1
}

public sealed class AppSettings
{
    private const string RunKeyPath = @"Software\Microsoft\Windows\CurrentVersion\Run";
    private const string StartupValueName = "MatrixSpiderWallpaper";

    private static readonly string SettingsDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "MatrixSpiderWallpaper");

    private static readonly string SettingsPath = Path.Combine(SettingsDir, "settings.json");

    public DisplayMode Mode { get; set; } = DisplayMode.DesktopWallpaper;
    public WebClickScope ClickScope { get; set; } = WebClickScope.Anywhere;
    public bool MatrixRainEnabled { get; set; } = true;
    public float SpiderSpeed { get; set; } = 1.0f;   // 0.7 = Chill, 1.0 = Normal, 1.45 = Hyper
    public float SpiderScale { get; set; } = 1.0f;   // 0.8 = Compact, 1.0 = Normal, 1.25 = Large
    public bool Paused { get; set; } = false;

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(SettingsPath))
            {
                string json = File.ReadAllText(SettingsPath);
                var loaded = JsonSerializer.Deserialize<AppSettings>(json);
                if (loaded is not null)
                {
                    loaded.Paused = false;
                    return loaded;
                }
            }
        }
        catch
        {
            // Fall back to defaults on corrupt settings file
        }
        return new AppSettings();
    }

    public void Save()
    {
        try
        {
            Directory.CreateDirectory(SettingsDir);
            string json = JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(SettingsPath, json);
        }
        catch
        {
            // Non-fatal
        }
    }

    public static bool IsStartupEnabled()
    {
        try
        {
            using var key = Registry.CurrentUser.OpenSubKey(RunKeyPath, writable: false);
            return key?.GetValue(StartupValueName) is string s && !string.IsNullOrWhiteSpace(s);
        }
        catch
        {
            return false;
        }
    }

    public static void SetStartupEnabled(bool enable)
    {
        try
        {
            using var key = Registry.CurrentUser.OpenSubKey(RunKeyPath, writable: true);
            if (key is null) return;

            if (enable)
            {
                string? exePath = Environment.ProcessPath;
                if (!string.IsNullOrWhiteSpace(exePath))
                {
                    key.SetValue(StartupValueName, $"\"{exePath}\"");
                }
            }
            else
            {
                key.DeleteValue(StartupValueName, throwOnMissingValue: false);
            }
        }
        catch
        {
            // Non-fatal
        }
    }
}
