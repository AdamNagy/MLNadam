using SkiaSharp;
using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction.Tests;

internal sealed class TestImages : IDisposable
{
    public string DirectoryPath { get; } = Path.Combine(Path.GetTempPath(), $"clothing-tests-{Guid.NewGuid():N}");
    public string ImagePath => Path.Combine(DirectoryPath, "input.png");
    public string OutputPath => Path.Combine(DirectoryPath, "output");

    public TestImages()
    {
        Directory.CreateDirectory(DirectoryPath);
        using var bitmap = CreateBitmap();
        using var image = SKImage.FromBitmap(bitmap);
        using var data = image.Encode(SKEncodedImageFormat.Png, 100);
        File.WriteAllBytes(ImagePath, data.ToArray());
    }

    public static SKBitmap CreateBitmap()
    {
        var bitmap = new SKBitmap(200, 300);
        using var canvas = new SKCanvas(bitmap);
        using var paint = new SKPaint();
        paint.Color = SKColors.Red;
        canvas.DrawRect(0, 0, 100, 150, paint);
        paint.Color = SKColors.Green;
        canvas.DrawRect(100, 0, 100, 150, paint);
        paint.Color = SKColors.Blue;
        canvas.DrawRect(0, 150, 100, 150, paint);
        paint.Color = SKColors.Yellow;
        canvas.DrawRect(100, 150, 100, 150, paint);
        return bitmap;
    }

    public static Pose StandingPose()
    {
        var points = Enumerable.Repeat(new KeyPoint(0, 0, 0), 17).ToArray();
        points[5] = new(80, 40, 0.95);
        points[6] = new(120, 40, 0.95);
        points[7] = new(65, 75, 0.8);
        points[8] = new(135, 75, 0.8);
        points[11] = new(85, 110, 0.9);
        points[12] = new(115, 110, 0.9);
        points[13] = new(85, 175, 0.85);
        points[14] = new(115, 175, 0.85);
        points[15] = new(85, 240, 0.9);
        points[16] = new(115, 240, 0.9);
        return new Pose(0, "person", 0.95, new BoundingBox(50, 10, 150, 280), points);
    }

    public static Pose WithPoint(Pose pose, int index, KeyPoint point)
    {
        var points = pose.KeyPoints.ToArray();
        points[index] = point;
        return pose with { KeyPoints = points };
    }

    public string WriteOrientedJpeg(int orientation)
    {
        using var bitmap = CreateBitmap();
        using var image = SKImage.FromBitmap(bitmap);
        using var data = image.Encode(SKEncodedImageFormat.Jpeg, 100);
        var jpeg = data.ToArray();
        byte[] exif =
        [
            0xff, 0xe1, 0, 0x22, 0x45, 0x78, 0x69, 0x66, 0, 0,
            0x49, 0x49, 0x2a, 0, 8, 0, 0, 0, 1, 0,
            0x12, 1, 3, 0, 1, 0, 0, 0, (byte)orientation, 0, 0, 0, 0, 0, 0, 0
        ];
        var path = Path.Combine(DirectoryPath, $"orientation-{orientation}.jpg");
        using var output = File.Create(path);
        output.Write(jpeg.AsSpan(0, 2));
        output.Write(exif);
        output.Write(jpeg.AsSpan(2));
        return path;
    }

    public void Dispose() => Directory.Delete(DirectoryPath, recursive: true);
}

internal sealed class RecordingPoseEstimator(Func<int, int, IReadOnlyList<Pose>> poses) : IPoseEstimator
{
    public int Width { get; private set; }
    public int Height { get; private set; }
    public SKColor TopLeftColor { get; private set; }
    public SKColor TopRightColor { get; private set; }
    public double Confidence { get; private set; }
    public double Iou { get; private set; }

    public IReadOnlyList<Pose> Estimate(Stream imageStream, double confidence = 0.25, double iou = 0.7)
    {
        using var bitmap = SKBitmap.Decode(imageStream);
        Width = bitmap.Width;
        Height = bitmap.Height;
        var insetX = Math.Min(10, bitmap.Width - 1);
        var insetY = Math.Min(10, bitmap.Height - 1);
        TopLeftColor = bitmap.GetPixel(insetX, insetY);
        TopRightColor = bitmap.GetPixel(bitmap.Width - insetX - 1, insetY);
        Confidence = confidence;
        Iou = iou;
        return poses(Width, Height);
    }
}
