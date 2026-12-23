namespace MatrixSpiderWallpaper;

internal struct Vec2
{
    public float X;
    public float Y;

    public Vec2(float x, float y) { X = x; Y = y; }
    public float Length() => MathF.Sqrt(X * X + Y * Y);
    public float LengthSq() => X * X + Y * Y;

    public static Vec2 operator +(Vec2 a, Vec2 b) => new(a.X + b.X, a.Y + b.Y);
    public static Vec2 operator -(Vec2 a, Vec2 b) => new(a.X - b.X, a.Y - b.Y);
    public static Vec2 operator *(Vec2 a, float s) => new(a.X * s, a.Y * s);
    public static Vec2 Lerp(Vec2 a, Vec2 b, float t) => new(a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t);
}

internal struct Vec3
{
    public float X;
    public float Y;
    public float Z;

    public Vec3(float x, float y, float z) { X = x; Y = y; Z = z; }

    public Vec2 Project() => new(X, Y - Z * 0.52f);
}

internal sealed class SpiderLeg
{
    public int Index;
    public int GaitGroup; // 0 = {0,3,4,7}, 1 = {1,2,5,6}
    public int Side;      // -1 = left, +1 = right

    public float SocketFwd;
    public float SocketSide;
    public float RestAngle;
    public float RestDist;
    public float FemurLen;
    public float TibiaLen;
    public float BendDir; // +1 or -1 planar arachnid knee bend direction

    // Ground-plane foot state
    public Vec2 FootPos;
    public Vec2 StepStart;
    public Vec2 StepTarget;
    public float FootZ;
    public bool IsStepping;
    public float StepProgress;
    public float StepDuration;
    public float StepLiftHeight;
    public float LandingFlash; // 1 -> 0 glow pulse when claw plants

    // Computed 3D joints each frame
    public Vec3 Coxa;
    public Vec3 FemurMid;
    public Vec3 Knee;
    public Vec3 TibiaMid;
    public Vec3 Claw;
}

internal sealed class WebShot
{
    public Vec2 StartPos;
    public Vec2 TargetPos;
    public Vec2 CurrentPos;
    public float Progress;     // 0 -> 1 flight
    public float FlightTime;
    public bool Impacted;
    public float TetherAge;
    public float TetherMaxAge;
    public float WavePhase;
}

internal sealed class SpiderWeb
{
    public Vec2 Center;
    public float Radius;
    public float Age;
    public float MaxAge;
    public float BloomTime;
    public float[] SpokeAngles = Array.Empty<float>();
    public float[] SpokeLengths = Array.Empty<float>();
    public int RingCount;
    public float RotationSeed;
    public List<Vec2> BridgeTargets = new(2);
    public float PulseBoost;
}

internal struct GlitchStreak
{
    public float X;
    public float Y;
    public float Length;
    public float Age;
    public float MaxAge;
    public float Intensity;
}

internal struct AsciiShard
{
    public float X;
    public float Y;
    public float Vx;
    public float Vy;
    public float Age;
    public float MaxAge;
    public float Intensity;
    public char Glyph;
    public bool BrightCore;
}

internal sealed class MatrixRainColumn
{
    public int ColIndex;
    public float HeadRow;
    public float Speed;
    public int TrailLength;
    public float MutateTimer;
    public float BrightnessScale;
    public char[] Chars = Array.Empty<char>();
}

internal sealed class SpiderEngine
{
    public const int LegCount = 8;

    private readonly Random _rng = new();

    public int Width { get; private set; }
    public int Height { get; private set; }

    // Spider kinematic state
    public Vec2 BodyPos;
    public Vec2 BodyVel;
    public float BodyZ = 28f;
    public float Heading = -MathF.PI * 0.35f;
    public float AbdomenHeading = -MathF.PI * 0.35f;
    public Vec2 AbdomenPos;
    public Vec2 HeadPos;
    public Vec2 MouthPos;
    public Vec2 LeftPalpTip;
    public Vec2 RightPalpTip;

    public float RecoilAmount;       // 0..1 snappy kick when shooting web
    public float ShootFlare;         // 0..1 pedipalp & eye flare
    public float MuzzleFlash;        // 0..1 bright green burst at mouth
    public float Time;
    public Vec2 MousePos;
    public bool HasMouseInput;

    public readonly SpiderLeg[] Legs = new SpiderLeg[LegCount];
    public readonly List<WebShot> ActiveShots = new(16);
    public readonly List<SpiderWeb> ActiveWebs = new(16);
    public readonly List<GlitchStreak> Streaks = new(128);
    public readonly List<AsciiShard> Shards = new(256);
    public MatrixRainColumn[] RainColumns = Array.Empty<MatrixRainColumn>();

    private float _glitchSpawnAccum;
    private float _scale = 1.0f;
    private int _gridCols;
    private int _gridRows;

    public SpiderEngine(int width, int height, float initialScale = 1.0f)
    {
        _scale = initialScale;
        Resize(width, height, resetSpider: true);
    }

    public void Resize(int width, int height, bool resetSpider = false)
    {
        Width = Math.Max(320, width);
        Height = Math.Max(240, height);
        _gridCols = Math.Max(1, Width / GlyphAtlas.CellW);
        _gridRows = Math.Max(1, Height / GlyphAtlas.CellH);

        if (resetSpider || Legs[0] is null)
        {
            BodyPos = new Vec2(Width * 0.5f, Height * 0.55f);
            MousePos = new Vec2(Width * 0.5f + 160f, Height * 0.42f);
            BodyVel = new Vec2(0, 0);
            Heading = -0.6f;
            AbdomenHeading = Heading;
            InitLegs();
        }
        else
        {
            BodyPos.X = Math.Clamp(BodyPos.X, 40f, Width - 40f);
            BodyPos.Y = Math.Clamp(BodyPos.Y, 40f, Height - 40f);
        }

        InitMatrixRain();
        UpdateBodyDerivedGeometry();
        SolveAllLegsIK();
    }

    private void InitLegs()
    {
        // Alternating tetrapod gait: Group 0 = {0, 3, 4, 7}, Group 1 = {1, 2, 5, 6}
        // Wide, sleek, zero-crossing arachnid stance (Black Widow / Cyber-Arachnid proportions):
        // Knees fan cleanly at ±50°, ±86°, ±106°, ±134°; feet span ±26°, ±64°, ±126°, ±156°!
        var specs = new (int idx, int side, int group, float sockFwd, float sockSide, float restDeg, float restDist, float l1, float l2, float bend)[]
        {
            (0, -1, 0, +15f, -11f,  -26f, 214f, 104f, 132f, -1f),
            (1, +1, 1, +15f, +11f,  +26f, 214f, 104f, 132f, +1f),

            (2, -1, 1,  +5f, -15f,  -74f, 194f,  94f, 116f, -1f),
            (3, +1, 0,  +5f, +15f,  +74f, 194f,  94f, 116f, +1f),

            (4, -1, 0,  -6f, -15f, -128f, 194f,  94f, 116f, +1f),
            (5, +1, 1,  -6f, +15f, +128f, 194f,  94f, 116f, -1f),

            (6, -1, 1, -15f, -11f, -158f, 222f, 106f, 136f, +1f),
            (7, +1, 0, -15f, +11f, +158f, 222f, 106f, 136f, -1f),
        };

        for (int i = 0; i < LegCount; i++)
        {
            var s = specs[i];
            var leg = new SpiderLeg
            {
                Index = s.idx,
                Side = s.side,
                GaitGroup = s.group,
                SocketFwd = s.sockFwd,
                SocketSide = s.sockSide,
                RestAngle = s.restDeg * (MathF.PI / 180f),
                RestDist = s.restDist,
                FemurLen = s.l1,
                TibiaLen = s.l2,
                BendDir = s.bend,
                StepDuration = 0.13f,
                StepLiftHeight = 36f
            };
            leg.FootPos = ComputeIdealFootPos(leg, new Vec2(0, 0));
            leg.StepStart = leg.FootPos;
            leg.StepTarget = leg.FootPos;
            Legs[i] = leg;
        }
    }

    private void InitMatrixRain()
    {
        // Clean spaced Matrix columns (every 3rd column on 7px grid -> ~21px horizontal spacing)
        int step = 3;
        int count = Math.Max(20, _gridCols / step);
        RainColumns = new MatrixRainColumn[count];
        for (int i = 0; i < count; i++)
        {
            int col = Math.Min(_gridCols - 1, i * step + (i % 2));

            int trail = _rng.Next(12, 32);
            var chars = new char[_gridRows];
            for (int r = 0; r < _gridRows; r++)
            {
                chars[r] = GlyphAtlas.MatrixRainChars[_rng.Next(GlyphAtlas.MatrixRainChars.Length)];
            }

            RainColumns[i] = new MatrixRainColumn
            {
                ColIndex = col,
                HeadRow = (float)(_rng.NextDouble() * (_gridRows + trail) - trail),
                Speed = (float)(5.5 + _rng.NextDouble() * 11.5),
                TrailLength = trail,
                MutateTimer = (float)(_rng.NextDouble() * 0.25),
                BrightnessScale = (float)(0.52 + _rng.NextDouble() * 0.48),
                Chars = chars
            };
        }
    }

    public void SetMousePosition(float x, float y)
    {
        MousePos = new Vec2(x, y);
        HasMouseInput = true;
    }

    public void ClearWebs()
    {
        ActiveShots.Clear();
        ActiveWebs.Clear();
    }

    /// <summary>
    /// Fires an ASCII Matrix silk projectile from the spider's mouth toward (targetX, targetY).
    /// On impact, blooms an elastic radial + spiral ASCII spiderweb.
    /// </summary>
    public void ShootWeb(float targetX, float targetY)
    {
        targetX = Math.Clamp(targetX, 16f, Width - 16f);
        targetY = Math.Clamp(targetY, 16f, Height - 16f);

        Vec2 toTarget = new Vec2(targetX, targetY) - BodyPos;
        float dist = toTarget.Length();
        if (dist > 4f)
        {
            float aimAngle = MathF.Atan2(toTarget.Y, toTarget.X);
            // Snap partially toward shot target for instant kinetic responsiveness
            Heading = LerpAngle(Heading, aimAngle, 0.58f);
            // Small recoil kickback opposite to shot direction
            float nx = toTarget.X / dist;
            float ny = toTarget.Y / dist;
            BodyVel.X -= nx * 175f * _scale;
            BodyVel.Y -= ny * 175f * _scale;
        }

        UpdateBodyDerivedGeometry();

        RecoilAmount = 1.0f;
        ShootFlare = 1.0f;
        MuzzleFlash = 1.0f;

        float flightTime = Math.Clamp(dist / 2100f, 0.11f, 0.28f);
        var shot = new WebShot
        {
            StartPos = MouthPos,
            TargetPos = new Vec2(targetX, targetY),
            CurrentPos = MouthPos,
            Progress = 0f,
            FlightTime = flightTime,
            Impacted = false,
            TetherAge = 0f,
            TetherMaxAge = 1.35f,
            WavePhase = (float)(_rng.NextDouble() * MathF.Tau)
        };
        ActiveShots.Add(shot);

        // Spawn Matrix green ASCII muzzle sparks
        float baseAng = MathF.Atan2(targetY - MouthPos.Y, targetX - MouthPos.X);
        for (int i = 0; i < 12; i++)
        {
            float ang = baseAng + (float)(_rng.NextDouble() - 0.5) * 1.1f;
            float spd = (float)(110.0 + _rng.NextDouble() * 320.0);
            SpawnShard(MouthPos.X, MouthPos.Y, MathF.Cos(ang) * spd, MathF.Sin(ang) * spd,
                0.28f + (float)_rng.NextDouble() * 0.25f, 1.0f, brightCore: i < 5);
        }

        // Horizontal glitch flash across spider head
        SpawnStreak(MouthPos.X, MouthPos.Y, 95f + (float)_rng.NextDouble() * 140f, 0.16f, 0.95f);
    }

    public void Update(float dt, AppSettings settings)
    {
        dt = Math.Clamp(dt, 0.001f, 0.05f);
        _scale = settings.SpiderScale;
        float speedMult = settings.SpiderSpeed;
        Time += dt;

        // Decay shoot feedback
        RecoilAmount = MathF.Max(0f, RecoilAmount - dt * 4.5f);
        ShootFlare = MathF.Max(0f, ShootFlare - dt * 2.4f);
        MuzzleFlash = MathF.Max(0f, MuzzleFlash - dt * 7.0f);

        // 1. Update spider steering & pursuit toward cursor
        UpdateSpiderMovement(dt, speedMult);

        // 2. Update derived body geometry (abdomen, head, mouth, pedipalps)
        UpdateBodyDerivedGeometry();

        // 3. Update alternating tetrapod gait & 3D IK legs
        UpdateGaitAndLegs(dt, speedMult);

        // 4. Update active web shots & blooming ASCII spiderwebs
        UpdateWebs(dt);

        // 5. Update glitch streaks, ASCII shards, and Matrix digital rain
        UpdateEffects(dt, settings.MatrixRainEnabled);
    }

    private void UpdateSpiderMovement(float dt, float speedMult)
    {
        Vec2 target = HasMouseInput ? MousePos : new Vec2(Width * 0.5f, Height * 0.5f);
        Vec2 toCursor = target - BodyPos;
        float dist = toCursor.Length();

        float stopRadius = 64f * _scale;
        float slowRadius = 210f * _scale;

        if (dist > 6f)
        {
            float targetAngle = MathF.Atan2(toCursor.Y, toCursor.X);
            float turnSpeed = (dist > stopRadius ? 8.2f : 5.2f) * speedMult;
            Heading = LerpAngle(Heading, targetAngle, 1f - MathF.Exp(-turnSpeed * dt));
        }

        Vec2 desiredVel = new(0, 0);
        if (dist > stopRadius)
        {
            float maxSpeed = 520f * speedMult * MathF.Sqrt(_scale);
            float ramp = Math.Clamp((dist - stopRadius) / MathF.Max(1f, slowRadius - stopRadius), 0f, 1f);
            // Smooth ease-out speed curve so it starts creeping immediately on small mouse moves
            float desiredSpeed = maxSpeed * (0.18f + 0.82f * MathF.Pow(ramp, 0.72f));

            // Steer primarily along current heading blended with direct vector for organic scurrying
            Vec2 dirToCursor = new(toCursor.X / dist, toCursor.Y / dist);
            Vec2 forward = new(MathF.Cos(Heading), MathF.Sin(Heading));
            float align = Math.Clamp(dirToCursor.X * forward.X + dirToCursor.Y * forward.Y, 0.25f, 1f);
            desiredVel = dirToCursor * (desiredSpeed * align);
        }
        else if (dist < 36f * _scale && dist > 1f)
        {
            // Gently back up a hair if the cursor lands right on top of the torso
            Vec2 away = new(-toCursor.X / dist, -toCursor.Y / dist);
            desiredVel = away * (55f * _scale);
        }

        float accelRate = dist > stopRadius ? 7.5f : 9.5f;
        float blend = 1f - MathF.Exp(-accelRate * dt);
        BodyVel = Vec2.Lerp(BodyVel, desiredVel, blend);

        BodyPos += BodyVel * dt;

        // Keep spider gracefully inside screen bounds
        float margin = 32f * _scale;
        BodyPos.X = Math.Clamp(BodyPos.X, margin, Width - margin);
        BodyPos.Y = Math.Clamp(BodyPos.Y, margin, Height - margin);

        // Abdomen follows heading with realistic elastic lag
        float abdomenFollow = 1f - MathF.Exp(-5.5f * dt);
        AbdomenHeading = LerpAngle(AbdomenHeading, Heading, abdomenFollow);

        // Organic breathing + stride bounce + recoil rear-up
        float speed = BodyVel.Length();
        float breath = MathF.Sin(Time * 2.9f) * 2.5f;
        float strideBob = MathF.Sin(Time * 15f) * Math.Clamp(speed / 350f, 0f, 1f) * 3.5f;
        BodyZ = (28f + breath + strideBob + RecoilAmount * 14f) * _scale;
    }

    private void UpdateBodyDerivedGeometry()
    {
        float cosH = MathF.Cos(Heading);
        float sinH = MathF.Sin(Heading);
        float cosA = MathF.Cos(AbdomenHeading);
        float sinA = MathF.Sin(AbdomenHeading);

        // Abdomen sits behind cephalothorax with a sleek pinched arachnid waist (pedicel)
        float abdOffset = 54f * _scale;
        AbdomenPos = new Vec2(BodyPos.X - cosA * abdOffset, BodyPos.Y - sinA * abdOffset);

        // Head front & mouth position
        HeadPos = new Vec2(BodyPos.X + cosH * 22f * _scale, BodyPos.Y + sinH * 22f * _scale);
        MouthPos = new Vec2(BodyPos.X + cosH * 34f * _scale, BodyPos.Y + sinH * 34f * _scale);

        // Pedipalps (articulated front mandibles that twitch and flare on web-shot)
        float palpFlare = 0.36f + ShootFlare * 0.42f + MathF.Sin(Time * 6.5f) * 0.05f;
        float palpLen = (30f + ShootFlare * 10f) * _scale;
        LeftPalpTip = new Vec2(
            HeadPos.X + MathF.Cos(Heading - palpFlare) * palpLen,
            HeadPos.Y + MathF.Sin(Heading - palpFlare) * palpLen);
        RightPalpTip = new Vec2(
            HeadPos.X + MathF.Cos(Heading + palpFlare) * palpLen,
            HeadPos.Y + MathF.Sin(Heading + palpFlare) * palpLen);
    }

    private Vec2 ComputeIdealFootPos(SpiderLeg leg, Vec2 velocityLead)
    {
        float ang = Heading + leg.RestAngle;
        float dist = leg.RestDist * _scale;
        // Subtle organic idle micro-breathing in leg stance
        float sway = MathF.Sin(Time * 2.2f + leg.Index * 0.9f) * 2.5f * _scale;
        return new Vec2(
            BodyPos.X + MathF.Cos(ang) * (dist + sway) + velocityLead.X,
            BodyPos.Y + MathF.Sin(ang) * (dist + sway) + velocityLead.Y);
    }

    private void UpdateGaitAndLegs(float dt, float speedMult)
    {
        float speed = BodyVel.Length();
        Vec2 lead = BodyVel * Math.Clamp(0.18f + speed * 0.0002f, 0.14f, 0.28f);
        // Clamp lead distance so targets stay reachable
        float maxLead = 85f * _scale;
        float leadLen = lead.Length();
        if (leadLen > maxLead) lead = lead * (maxLead / leadLen);

        // Check active stepping progress per tetrapod group
        bool group0Busy = false;
        bool group1Busy = false;
        for (int i = 0; i < LegCount; i++)
        {
            var leg = Legs[i];
            if (leg.IsStepping && leg.StepProgress < 0.72f)
            {
                if (leg.GaitGroup == 0) group0Busy = true;
                else group1Busy = true;
            }
        }

        float stepThresh = (speed > 45f ? 52f : 32f) * _scale;
        float emergencyThresh = 132f * _scale;

        for (int i = 0; i < LegCount; i++)
        {
            var leg = Legs[i];
            leg.LandingFlash = MathF.Max(0f, leg.LandingFlash - dt * 4.2f);

            if (leg.IsStepping)
            {
                leg.StepProgress += dt / MathF.Max(0.055f, leg.StepDuration);
                if (leg.StepProgress >= 1f)
                {
                    leg.StepProgress = 1f;
                    leg.IsStepping = false;
                    leg.FootPos = leg.StepTarget;
                    leg.FootZ = 0f;
                    leg.LandingFlash = 1.0f;

                    // Spawn crisp Matrix footstep impact sparks when claw plants
                    OnClawLanded(leg.FootPos, speed);
                }
                else
                {
                    // Smooth cubic ease in-out for XY, crisp parabolic lift arc for Z
                    float t = leg.StepProgress;
                    float ease = t * t * (3f - 2f * t);
                    leg.FootPos = Vec2.Lerp(leg.StepStart, leg.StepTarget, ease);
                    leg.FootZ = MathF.Sin(t * MathF.PI) * leg.StepLiftHeight * _scale;
                }
            }
            else
            {
                Vec2 ideal = ComputeIdealFootPos(leg, lead);
                float err = (ideal - leg.FootPos).Length();
                bool oppositeBusy = leg.GaitGroup == 0 ? group1Busy : group0Busy;

                bool shouldStep = (err > stepThresh && !oppositeBusy) || err > emergencyThresh;
                if (shouldStep)
                {
                    leg.IsStepping = true;
                    leg.StepProgress = 0f;
                    leg.StepStart = leg.FootPos;
                    // Slight random natural variance so steps feel genuinely alive
                    float jitterX = (float)(_rng.NextDouble() - 0.5) * 10f * _scale;
                    float jitterY = (float)(_rng.NextDouble() - 0.5) * 10f * _scale;
                    leg.StepTarget = new Vec2(ideal.X + jitterX, ideal.Y + jitterY);
                    leg.StepDuration = Math.Clamp(0.185f / (speedMult * (1f + speed * 0.0014f)), 0.075f, 0.19f);
                    leg.StepLiftHeight = 36f + Math.Clamp(err * 0.22f, 0f, 26f);

                    if (leg.GaitGroup == 0) group0Busy = true;
                    else group1Busy = true;
                }
            }
        }

        SolveAllLegsIK();
    }

    private void SolveAllLegsIK()
    {
        float cosH = MathF.Cos(Heading);
        float sinH = MathF.Sin(Heading);
        float rightX = -sinH;
        float rightY = cosH;

        for (int i = 0; i < LegCount; i++)
        {
            var leg = Legs[i];

            float sf = leg.SocketFwd * _scale;
            float ss = leg.SocketSide * _scale;
            Vec3 coxa = new(
                BodyPos.X + cosH * sf + rightX * ss,
                BodyPos.Y + sinH * sf + rightY * ss,
                BodyZ * 0.75f);

            // Front legs rear up dynamically during web shoot!
            float extraFrontLift = (i <= 1 ? ShootFlare * 30f * _scale : 0f);
            Vec3 claw = new(leg.FootPos.X, leg.FootPos.Y, leg.FootZ + extraFrontLift);

            float dx = claw.X - coxa.X;
            float dy = claw.Y - coxa.Y;
            float l1 = leg.FemurLen * _scale;
            float l2 = leg.TibiaLen * _scale;

            // Sleek 2D planar analytical IK with arachnid bend direction
            float d = Math.Clamp(MathF.Sqrt(dx * dx + dy * dy), MathF.Abs(l1 - l2) + 14f * _scale, (l1 + l2) - 4f * _scale);
            float baseAng = MathF.Atan2(dy, dx);
            float cosA = Math.Clamp((l1 * l1 + d * d - l2 * l2) / (2f * l1 * d + 1e-6f), -1f, 1f);
            float kneeAng = baseAng + leg.BendDir * MathF.Acos(cosA);

            // Balanced 3D lift arch so legs look 3D without collapsing vertical silhouettes
            float archZ = (20f + (leg.IsStepping ? leg.FootZ * 0.55f : 0f)) * _scale;
            Vec3 knee = new(
                coxa.X + MathF.Cos(kneeAng) * l1,
                coxa.Y + MathF.Sin(kneeAng) * l1,
                coxa.Z + archZ);

            // 4-segment articulated joint points for subtle organic curve
            Vec3 femurMid = new(
                coxa.X + (knee.X - coxa.X) * 0.52f,
                coxa.Y + (knee.Y - coxa.Y) * 0.52f,
                coxa.Z + (knee.Z - coxa.Z) * 0.52f + 4f * _scale);

            Vec3 tibiaMid = new(
                knee.X + (claw.X - knee.X) * 0.56f,
                knee.Y + (claw.Y - knee.Y) * 0.56f,
                knee.Z + (claw.Z - knee.Z) * 0.56f + 4f * _scale);

            leg.Coxa = coxa;
            leg.FemurMid = femurMid;
            leg.Knee = knee;
            leg.TibiaMid = tibiaMid;
            leg.Claw = claw;
        }
    }

    private void OnClawLanded(Vec2 pos, float speed)
    {
        int sparkCount = speed > 140f ? 4 : 2;
        for (int s = 0; s < sparkCount; s++)
        {
            float ang = (float)(_rng.NextDouble() * MathF.Tau);
            float spd = (float)(28.0 + _rng.NextDouble() * 95.0);
            SpawnShard(pos.X, pos.Y, MathF.Cos(ang) * spd, MathF.Sin(ang) * spd,
                0.28f + (float)_rng.NextDouble() * 0.35f, 0.85f, brightCore: s == 0);
        }

        if (_rng.NextDouble() < 0.55)
        {
            SpawnStreak(pos.X, pos.Y, 36f + (float)_rng.NextDouble() * 75f, 0.14f, 0.72f);
        }
    }

    private void UpdateWebs(float dt)
    {
        // Update flying silk shots & lingering vibrating tethers
        for (int i = ActiveShots.Count - 1; i >= 0; i--)
        {
            var shot = ActiveShots[i];
            shot.StartPos = MouthPos; // Keep silk attached to spider's mouth while active
            shot.WavePhase += dt * 36f;

            if (!shot.Impacted)
            {
                shot.Progress += dt / shot.FlightTime;
                if (shot.Progress >= 1f)
                {
                    shot.Progress = 1f;
                    shot.CurrentPos = shot.TargetPos;
                    shot.Impacted = true;
                    SpawnBloomingWeb(shot.TargetPos);
                }
                else
                {
                    // Fast snappy projectile curve
                    float ease = 1f - MathF.Pow(1f - shot.Progress, 2.2f);
                    shot.CurrentPos = Vec2.Lerp(shot.StartPos, shot.TargetPos, ease);

                    // Trail glowing ASCII sparks along the flying silk bolt
                    if (_rng.NextDouble() < 0.75)
                    {
                        SpawnShard(
                            shot.CurrentPos.X + (float)(_rng.NextDouble() - 0.5) * 10f,
                            shot.CurrentPos.Y + (float)(_rng.NextDouble() - 0.5) * 10f,
                            (float)(_rng.NextDouble() - 0.5) * 60f,
                            (float)(_rng.NextDouble() - 0.5) * 60f,
                            0.24f, 0.9f, brightCore: true);
                    }
                }
            }
            else
            {
                shot.TetherAge += dt;
                if (shot.TetherAge >= shot.TetherMaxAge)
                {
                    ActiveShots.RemoveAt(i);
                }
            }
        }

        // Update active blooming spiderwebs
        for (int i = ActiveWebs.Count - 1; i >= 0; i--)
        {
            var web = ActiveWebs[i];
            web.Age += dt;
            web.PulseBoost = MathF.Max(0f, web.PulseBoost - dt * 2.5f);

            // Light up web when spider crawls across it!
            float distToSpider = (BodyPos - web.Center).Length();
            if (distToSpider < web.Radius + 75f * _scale)
            {
                web.PulseBoost = MathF.Max(web.PulseBoost, 0.65f);
            }

            // Spawn dissolving Matrix glyphs during final fade-out
            float remaining = web.MaxAge - web.Age;
            if (remaining < 2.2f && _rng.NextDouble() < 0.45)
            {
                float a = (float)(_rng.NextDouble() * MathF.Tau);
                float r = (float)(_rng.NextDouble() * web.Radius);
                SpawnShard(
                    web.Center.X + MathF.Cos(a) * r,
                    web.Center.Y + MathF.Sin(a) * r,
                    (float)(_rng.NextDouble() - 0.5) * 18f,
                    42f + (float)_rng.NextDouble() * 55f,
                    0.45f, 0.7f, brightCore: false);
            }

            if (web.Age >= web.MaxAge)
            {
                ActiveWebs.RemoveAt(i);
            }
        }
    }

    private void SpawnBloomingWeb(Vec2 center)
    {
        int spokes = _rng.Next(8, 12);
        float radius = (82f + (float)_rng.NextDouble() * 44f) * _scale;
        float baseRot = (float)(_rng.NextDouble() * MathF.Tau);

        var angles = new float[spokes];
        var lengths = new float[spokes];
        for (int i = 0; i < spokes; i++)
        {
            float jitter = (float)(_rng.NextDouble() - 0.5) * (MathF.Tau / spokes) * 0.24f;
            angles[i] = baseRot + (i * MathF.Tau / spokes) + jitter;
            lengths[i] = radius * (0.84f + (float)_rng.NextDouble() * 0.30f);
        }

        var web = new SpiderWeb
        {
            Center = center,
            Radius = radius,
            Age = 0f,
            MaxAge = 14.5f,
            BloomTime = 0.28f,
            SpokeAngles = angles,
            SpokeLengths = lengths,
            RingCount = _rng.Next(4, 6),
            RotationSeed = baseRot,
            PulseBoost = 1.0f
        };

        // Connect to up to 2 nearby existing webs with shimmering silk bridge threads!
        foreach (var existing in ActiveWebs)
        {
            if (web.BridgeTargets.Count >= 2) break;
            float d = (existing.Center - center).Length();
            if (d > radius * 0.9f && d < 460f * _scale)
            {
                web.BridgeTargets.Add(existing.Center);
                existing.PulseBoost = MathF.Max(existing.PulseBoost, 0.85f);
            }
        }

        // Cap simultaneous webs cleanly so old ones dissolve gracefully
        const int maxWebs = 10;
        if (ActiveWebs.Count >= maxWebs)
        {
            ActiveWebs[0].Age = MathF.Max(ActiveWebs[0].Age, ActiveWebs[0].MaxAge - 1.8f);
        }
        ActiveWebs.Add(web);

        // Impact Matrix spark explosion!
        for (int s = 0; s < 22; s++)
        {
            float ang = (float)(_rng.NextDouble() * MathF.Tau);
            float spd = (float)(75.0 + _rng.NextDouble() * 290.0);
            SpawnShard(center.X, center.Y, MathF.Cos(ang) * spd, MathF.Sin(ang) * spd,
                0.35f + (float)_rng.NextDouble() * 0.35f, 1.0f, brightCore: s < 8);
        }

        // Glitch tear flashes at impact
        for (int g = 0; g < 3; g++)
        {
            SpawnStreak(
                center.X + (float)(_rng.NextDouble() - 0.5) * 40f,
                center.Y + (float)(_rng.NextDouble() - 0.5) * 40f,
                90f + (float)_rng.NextDouble() * 170f,
                0.18f + (float)_rng.NextDouble() * 0.12f,
                0.95f);
        }
    }

    private void UpdateEffects(float dt, bool rainEnabled)
    {
        float speed = BodyVel.Length();

        // Emit crisp ambient horizontal Matrix glitch streaks & ASCII shards around the spider (signature video vibe!)
        _glitchSpawnAccum += dt * (8.5f + speed * 0.045f);
        while (_glitchSpawnAccum >= 1f)
        {
            _glitchSpawnAccum -= 1f;
            float ox = (float)(_rng.NextDouble() - 0.5) * 320f * _scale;
            float oy = (float)(_rng.NextDouble() - 0.5) * 260f * _scale;
            SpawnStreak(
                BodyPos.X + ox,
                BodyPos.Y + oy,
                65f + (float)_rng.NextDouble() * 190f * _scale,
                0.11f + (float)_rng.NextDouble() * 0.18f,
                0.55f + (float)_rng.NextDouble() * 0.42f);

            // Floating ASCII glitch shards drifting off spider body & legs
            if (_rng.NextDouble() < 0.72)
            {
                SpawnShard(
                    BodyPos.X + ox * 0.85f,
                    BodyPos.Y + oy * 0.85f,
                    -BodyVel.X * 0.14f + (float)(_rng.NextDouble() - 0.5) * 55f,
                    -BodyVel.Y * 0.14f + (float)(_rng.NextDouble() - 0.5) * 55f,
                    0.42f + (float)_rng.NextDouble() * 0.55f,
                    0.78f,
                    brightCore: _rng.NextDouble() < 0.22);
            }
        }

        // Update streaks
        for (int i = Streaks.Count - 1; i >= 0; i--)
        {
            var s = Streaks[i];
            s.Age += dt;
            if (s.Age >= s.MaxAge) Streaks.RemoveAt(i);
            else Streaks[i] = s;
        }

        // Update shards
        for (int i = Shards.Count - 1; i >= 0; i--)
        {
            var p = Shards[i];
            p.Age += dt;
            if (p.Age >= p.MaxAge)
            {
                Shards.RemoveAt(i);
                continue;
            }
            p.X += p.Vx * dt;
            p.Y += p.Vy * dt;
            p.Vx *= MathF.Exp(-2.8f * dt);
            p.Vy *= MathF.Exp(-2.8f * dt);
            if (_rng.NextDouble() < dt * 12f)
            {
                p.Glyph = GlyphAtlas.GlitchChars[_rng.Next(GlyphAtlas.GlitchChars.Length)];
            }
            Shards[i] = p;
        }

        // Update Matrix digital rain
        if (rainEnabled)
        {
            for (int i = 0; i < RainColumns.Length; i++)
            {
                var col = RainColumns[i];
                col.HeadRow += col.Speed * dt;
                if (col.HeadRow - col.TrailLength > _gridRows + 2)
                {
                    col.HeadRow = -(float)(_rng.NextDouble() * 14.0 + 1.0);
                    col.Speed = (float)(4.5 + _rng.NextDouble() * 9.5);
                    col.TrailLength = _rng.Next(9, 26);
                    col.BrightnessScale = (float)(0.42 + _rng.NextDouble() * 0.58);
                }

                col.MutateTimer -= dt;
                if (col.MutateTimer <= 0f)
                {
                    col.MutateTimer = (float)(0.07 + _rng.NextDouble() * 0.18);
                    int r = _rng.Next(col.Chars.Length);
                    col.Chars[r] = GlyphAtlas.MatrixRainChars[_rng.Next(GlyphAtlas.MatrixRainChars.Length)];
                }
            }
        }
    }

    private void SpawnStreak(float x, float y, float len, float maxAge, float intensity)
    {
        if (Streaks.Count >= 96) Streaks.RemoveAt(0);
        Streaks.Add(new GlitchStreak
        {
            X = x,
            Y = y,
            Length = len,
            Age = 0f,
            MaxAge = maxAge,
            Intensity = intensity
        });
    }

    private void SpawnShard(float x, float y, float vx, float vy, float maxAge, float intensity, bool brightCore)
    {
        if (Shards.Count >= 220) Shards.RemoveAt(0);
        Shards.Add(new AsciiShard
        {
            X = x,
            Y = y,
            Vx = vx,
            Vy = vy,
            Age = 0f,
            MaxAge = maxAge,
            Intensity = intensity,
            Glyph = GlyphAtlas.GlitchChars[_rng.Next(GlyphAtlas.GlitchChars.Length)],
            BrightCore = brightCore
        });
    }

    private static float LerpAngle(float current, float target, float t)
    {
        float diff = target - current;
        while (diff > MathF.PI) diff -= MathF.Tau;
        while (diff < -MathF.PI) diff += MathF.Tau;
        return current + diff * t;
    }
}
