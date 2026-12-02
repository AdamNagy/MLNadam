using System.Text.Json;
using SkiaSharp;
using Xunit;
using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction.Tests;

public class ClothingExtractionServiceTests
{
    [Fact]
    public void ExtractionPersistsPersonSpecificCropsOriginalPixelsAndManifest()
    {
        using var files = new TestImages();
        var pose = TestImages.StandingPose();
        var estimator = new RecordingPoseEstimator((_, _) => [pose, pose]);
        var service = new ClothingExtractionService(estimator, PoseKeyPointLayout.Coco17,
            new() { PoseConfidence = 0.4, PoseIou = 0.6 });
        var result = service.Extract(files.ImagePath, files.OutputPath);
        Assert.Equal(ClothingExtractionStatus.Completed, result.Status);
        Assert.Equal(2, result.People.Count);
        Assert.Equal(0.4, estimator.Confidence);
        Assert.Equal(0.6, estimator.Iou);
        using var original = SKBitmap.Decode(files.ImagePath);
        foreach (var person in result.People)
        {
            Assert.Equal(4, person.Regions.Count);
            foreach (var region in person.Regions)
            {
                Assert.Equal(ClothingRegionStatus.Produced, region.Status);
                using var crop = SKBitmap.Decode(Path.Combine(files.OutputPath, region.FileName!));
                var box = region.Box!;
                Assert.Equal(box.Right - box.Left, crop.Width);
                Assert.Equal(box.Bottom - box.Top, crop.Height);
                Assert.Equal(original.GetPixel(box.Left, box.Top), crop.GetPixel(0, 0));
                Assert.Equal(original.GetPixel(box.Right - 1, box.Bottom - 1),
                    crop.GetPixel(crop.Width - 1, crop.Height - 1));
            }
        }
        Assert.Equal(8, result.People.SelectMany(p => p.Regions).Select(r => r.FileName).Distinct().Count());
        using var diagnostic = SKBitmap.Decode(Path.Combine(files.OutputPath, result.DiagnosticFileName));
        Assert.Equal(result.ImageWidth, diagnostic.Width);
        Assert.Equal(result.ImageHeight, diagnostic.Height);
        Assert.NotEqual(original.GetPixel(120, 40), diagnostic.GetPixel(120, 40));
        using var manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(files.OutputPath, "result.json")));
        Assert.Equal("Completed", manifest.RootElement.GetProperty("Status").GetString());
        Assert.Equal(2, manifest.RootElement.GetProperty("People").GetArrayLength());
    }

    [Fact]
    public void MissingRegionsDoNotProduceMisleadingImageFiles()
    {
        using var files = new TestImages();
        var pose = TestImages.WithPoint(TestImages.StandingPose(), 15, new KeyPoint(0, 0, 0.1));
        var service = new ClothingExtractionService(new RecordingPoseEstimator((_, _) => [pose]),
            PoseKeyPointLayout.Coco17);
        var result = service.Extract(files.ImagePath, files.OutputPath);
        Assert.Equal(2, result.People[0].Regions.Count(r => r.Status == ClothingRegionStatus.Produced));
        Assert.All(result.People[0].Regions.Where(r => r.Status != ClothingRegionStatus.Produced),
            region => Assert.Null(region.FileName));
        Assert.Equal(3, Directory.GetFiles(files.OutputPath, "*.png").Length);
    }

    [Fact]
    public void NoPeopleIsAnExplicitResultWithDiagnosticButNoCrops()
    {
        using var files = new TestImages();
        var service = new ClothingExtractionService(new RecordingPoseEstimator((_, _) => []),
            PoseKeyPointLayout.Coco17);
        var result = service.Extract(files.ImagePath, files.OutputPath);
        Assert.Equal(ClothingExtractionStatus.NoPeopleDetected, result.Status);
        Assert.Empty(result.People);
        Assert.Single(Directory.GetFiles(files.OutputPath, "*.png"));
        Assert.True(File.Exists(Path.Combine(files.OutputPath, "result.json")));
    }

    [Fact]
    public void DiagnosticSupportsImagesSmallerThanItsLabelFont()
    {
        using var files = new TestImages();
        using (var bitmap = new SKBitmap(8, 8))
        {
            bitmap.Erase(SKColors.White);
            using var image = SKImage.FromBitmap(bitmap);
            using var data = image.Encode(SKEncodedImageFormat.Png, 100);
            File.WriteAllBytes(files.ImagePath, data.ToArray());
        }
        var pose = TestImages.StandingPose();
        pose = pose with
        {
            KeyPoints = pose.KeyPoints.Select(p => p with { X = p.X / 25, Y = p.Y / 40 }).ToArray()
        };
        var service = new ClothingExtractionService(new RecordingPoseEstimator((_, _) => [pose]),
            PoseKeyPointLayout.Coco17, new() { MinimumCropSize = 1 });
        var result = service.Extract(files.ImagePath, files.OutputPath);
        Assert.Contains(result.People[0].Regions, r => r.Status == ClothingRegionStatus.Produced);
        using var diagnostic = SKBitmap.Decode(Path.Combine(files.OutputPath, result.DiagnosticFileName));
        Assert.Equal(8, diagnostic.Width);
        Assert.Equal(8, diagnostic.Height);
    }

    [Theory]
    [InlineData(1, "Red", "Green")]
    [InlineData(2, "Green", "Red")]
    [InlineData(3, "Yellow", "Blue")]
    [InlineData(4, "Blue", "Yellow")]
    [InlineData(5, "Red", "Blue")]
    [InlineData(6, "Blue", "Red")]
    [InlineData(7, "Yellow", "Green")]
    [InlineData(8, "Green", "Yellow")]
    public void AllExifOrientationsAreNormalizedBeforeInferenceAndCropping(
        int orientation, string topLeft, string topRight)
    {
        using var files = new TestImages();
        var input = files.WriteOrientedJpeg(orientation);
        var estimator = new RecordingPoseEstimator((width, height) =>
        {
            var pose = TestImages.StandingPose();
            return [pose with
            {
                KeyPoints = pose.KeyPoints.Select(p => p with
                {
                    X = p.X * width / 200, Y = p.Y * height / 300
                }).ToArray()
            }];
        });
        var service = new ClothingExtractionService(estimator, PoseKeyPointLayout.Coco17);
        var result = service.Extract(input, files.OutputPath);
        Assert.Equal(orientation >= 5 ? 300 : 200, estimator.Width);
        Assert.Equal(orientation >= 5 ? 200 : 300, estimator.Height);
        AssertColor(Color(topLeft), estimator.TopLeftColor);
        AssertColor(Color(topRight), estimator.TopRightColor);
        using var diagnostic = SKBitmap.Decode(Path.Combine(files.OutputPath, result.DiagnosticFileName));
        Assert.Equal(estimator.Width, diagnostic.Width);
        Assert.Equal(estimator.Height, diagnostic.Height);
        AssertColor(estimator.TopLeftColor, diagnostic.GetPixel(10, 10));

        var upper = result.People[0].Regions[0];
        using var crop = SKBitmap.Decode(Path.Combine(files.OutputPath, upper.FileName!));
        var normalizedCornerColor = upper.Box!.Left < result.ImageWidth / 2 ? Color(topLeft) : Color(topRight);
        AssertColor(normalizedCornerColor, crop.GetPixel(0, 0));
    }

    [Fact]
    public void NonEmptyOutputIsPreservedAndBadImagesOrLayoutsFailBeforeWriting()
    {
        using var files = new TestImages();
        var service = new ClothingExtractionService(new RecordingPoseEstimator((_, _) => []),
            PoseKeyPointLayout.Coco17);
        Directory.CreateDirectory(files.OutputPath);
        var sentinel = Path.Combine(files.OutputPath, "keep.txt");
        File.WriteAllText(sentinel, "keep");
        Assert.Throws<IOException>(() => service.Extract(files.ImagePath, files.OutputPath));
        Assert.Equal("keep", File.ReadAllText(sentinel));
        Assert.Single(Directory.GetFiles(files.OutputPath));

        var invalid = Path.Combine(files.DirectoryPath, "invalid.png");
        File.WriteAllText(invalid, "not an image");
        var newOutput = Path.Combine(files.DirectoryPath, "invalid-output");
        Assert.Throws<InvalidDataException>(() => service.Extract(invalid, newOutput));
        Assert.False(Directory.Exists(newOutput));

        var wrongPose = TestImages.StandingPose() with { KeyPoints = [] };
        service = new ClothingExtractionService(new RecordingPoseEstimator((_, _) => [wrongPose]),
            PoseKeyPointLayout.Coco17);
        Assert.Throws<NotSupportedException>(() => service.Extract(files.ImagePath, newOutput));
        Assert.False(Directory.Exists(newOutput));
    }

    private static SKColor Color(string name) => name switch
    {
        "Red" => SKColors.Red,
        "Green" => SKColors.Green,
        "Blue" => SKColors.Blue,
        "Yellow" => SKColors.Yellow,
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static void AssertColor(SKColor expected, SKColor actual)
    {
        Assert.InRange(Math.Abs(expected.Red - actual.Red), 0, 10);
        Assert.InRange(Math.Abs(expected.Green - actual.Green), 0, 10);
        Assert.InRange(Math.Abs(expected.Blue - actual.Blue), 0, 10);
    }
}
