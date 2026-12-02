using SkiaSharp;
using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction;

internal static class ImageCropper
{
    public static SKBitmap LoadNormalized(string imagePath)
    {
        using var stream = File.OpenRead(imagePath);
        using var codec = SKCodec.Create(stream)
            ?? throw new InvalidDataException($"Unable to decode image: {imagePath}");
        if ((long)codec.Info.Width * codec.Info.Height > 40_000_000)
            throw new InvalidDataException("Images larger than 40 megapixels are not supported.");
        using var decoded = new SKBitmap(codec.Info.Width, codec.Info.Height,
            SKColorType.Rgba8888, SKAlphaType.Premul);
        var result = codec.GetPixels(decoded.Info, decoded.GetPixels());
        if (result != SKCodecResult.Success)
            throw new InvalidDataException($"Unable to decode complete image: {result}");
        var origin = codec.EncodedOrigin;
        var swapDimensions = origin is SKEncodedOrigin.LeftTop or SKEncodedOrigin.RightTop
            or SKEncodedOrigin.RightBottom or SKEncodedOrigin.LeftBottom;
        var width = decoded.Width;
        var height = decoded.Height;
        var matrix = OrientationMatrix(origin, width, height);
        var normalized = new SKBitmap(swapDimensions ? height : width, swapDimensions ? width : height,
            SKColorType.Rgba8888, SKAlphaType.Premul);
        using var canvas = new SKCanvas(normalized);
        canvas.SetMatrix(matrix);
        canvas.DrawBitmap(decoded, 0, 0);
        return normalized;
    }

    private static SKMatrix OrientationMatrix(SKEncodedOrigin origin, int width, int height)
    {
        var (a, b, c, d, e, f) = origin switch
        {
            SKEncodedOrigin.TopLeft => (1f, 0f, 0f, 0f, 1f, 0f),
            SKEncodedOrigin.TopRight => (-1f, 0f, (float)width, 0f, 1f, 0f),
            SKEncodedOrigin.BottomRight => (-1f, 0f, (float)width, 0f, -1f, (float)height),
            SKEncodedOrigin.BottomLeft => (1f, 0f, 0f, 0f, -1f, (float)height),
            SKEncodedOrigin.LeftTop => (0f, 1f, 0f, 1f, 0f, 0f),
            SKEncodedOrigin.RightTop => (0f, -1f, (float)height, 1f, 0f, 0f),
            SKEncodedOrigin.RightBottom => (0f, -1f, (float)height, -1f, 0f, (float)width),
            SKEncodedOrigin.LeftBottom => (0f, 1f, 0f, -1f, 0f, (float)width),
            _ => throw new NotSupportedException($"Unsupported image orientation: {origin}")
        };
        return new SKMatrix
        {
            ScaleX = a, SkewX = b, TransX = c, SkewY = d, ScaleY = e, TransY = f, Persp2 = 1
        };
    }

    public static void SaveCrop(SKBitmap image, BoundingBox box, string path)
    {
        using var crop = new SKBitmap();
        if (!image.ExtractSubset(crop, new SKRectI(box.Left, box.Top, box.Right, box.Bottom)))
            throw new InvalidOperationException("Unable to extract the calculated image region.");
        SavePng(crop, path);
    }

    public static void SaveDiagnostic(SKBitmap image, IReadOnlyList<PersonClothingResult> people,
        double keyPointConfidence, string path)
    {
        using var diagnostic = image.Copy();
        using var canvas = new SKCanvas(diagnostic);
        var strokeWidth = Math.Clamp(image.Width / 500f, 2, 6);
        using var outline = new SKPaint { Style = SKPaintStyle.Stroke, StrokeWidth = strokeWidth, IsAntialias = true };
        using var fill = new SKPaint { Style = SKPaintStyle.Fill, IsAntialias = true };
        using var font = new SKFont(SKTypeface.Default, Math.Clamp(image.Width / 70f, 12, 32));
        foreach (var person in people)
        {
            foreach (var region in person.Regions.Where(r => r.Status == ClothingRegionStatus.Produced))
            {
                var box = region.Box!;
                var color = region.Type switch
                {
                    ClothingRegionType.UpperBody => SKColors.LimeGreen,
                    ClothingRegionType.LowerBody => SKColors.Orange,
                    ClothingRegionType.LeftShoe => SKColors.Cyan,
                    ClothingRegionType.RightShoe => SKColors.Magenta,
                    _ => throw new NotSupportedException($"Unsupported region: {region.Type}")
                };
                outline.Color = color;
                canvas.DrawRect(new SKRect(box.Left, box.Top, box.Right, box.Bottom), outline);
                fill.Color = SKColors.Black;
                var label = $"P{person.PersonIndex} {region.Type}";
                var labelY = Math.Clamp(box.Top + font.Size, Math.Min(font.Size, image.Height), image.Height);
                canvas.DrawText(label, box.Left + 2, labelY, font, fill);
            }
            fill.Color = SKColors.Red;
            foreach (var point in person.Pose.KeyPoints)
                if (point.Confidence is double confidence && confidence >= keyPointConfidence)
                    canvas.DrawCircle(point.X, point.Y, strokeWidth * 1.5f, fill);
        }
        SavePng(diagnostic, path);
    }

    private static void SavePng(SKBitmap bitmap, string path)
    {
        using var image = SKImage.FromBitmap(bitmap);
        using var data = image.Encode(SKEncodedImageFormat.Png, 100)
            ?? throw new InvalidOperationException("Unable to encode PNG image.");
        using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
        data.SaveTo(output);
    }
}
