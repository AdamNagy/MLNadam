using System.Text.Json;
using System.Text.Json.Serialization;
using SkiaSharp;
using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction;

public sealed class ClothingExtractionService
{
    private readonly IPoseEstimator _estimator;
    private readonly ClothingRegionCalculator _calculator;
    private readonly ClothingExtractionOptions _options;

    public ClothingExtractionService(IPoseEstimator estimator, PoseKeyPointLayout layout,
        ClothingExtractionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(estimator);
        _estimator = estimator;
        _options = options ?? new();
        _calculator = new(layout, _options);
    }

    public ClothingExtractionResult Extract(string imagePath, string outputDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(imagePath);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        var directory = Path.GetFullPath(outputDirectory);
        EnsureEmptyOutput(directory);
        using var image = ImageCropper.LoadNormalized(imagePath);
        IReadOnlyList<Pose> poses;
        using (var normalizedImage = SKImage.FromBitmap(image))
        using (var encoded = normalizedImage.Encode(SKEncodedImageFormat.Png, 100)
            ?? throw new InvalidOperationException("Unable to encode normalized image."))
        using (var stream = encoded.AsStream())
            poses = _estimator.Estimate(stream, _options.PoseConfidence, _options.PoseIou);
        var people = poses.Select((pose, index) => new PersonClothingResult(index, pose,
            _calculator.Calculate(pose, image.Width, image.Height).Select(region =>
                region.Status == ClothingRegionStatus.Produced
                    ? region with { FileName = $"person-{index:D3}-{region.Type}.png" }
                    : region).ToArray())).ToArray();
        var result = new ClothingExtractionResult(
            people.Length == 0 ? ClothingExtractionStatus.NoPeopleDetected : ClothingExtractionStatus.Completed,
            image.Width, image.Height, people, "diagnostic.png");

        Directory.CreateDirectory(directory);
        EnsureEmptyOutput(directory);
        foreach (var person in people)
            foreach (var region in person.Regions.Where(r => r.Status == ClothingRegionStatus.Produced))
                ImageCropper.SaveCrop(image, region.Box!, Path.Combine(directory, region.FileName!));
        ImageCropper.SaveDiagnostic(image, people, _options.KeyPointConfidence,
            Path.Combine(directory, result.DiagnosticFileName));
        using var manifest = new FileStream(Path.Combine(directory, "result.json"), FileMode.CreateNew, FileAccess.Write);
        JsonSerializer.Serialize(manifest, result, new JsonSerializerOptions
        {
            WriteIndented = true,
            Converters = { new JsonStringEnumConverter() }
        });
        return result;
    }

    private static void EnsureEmptyOutput(string directory)
    {
        if (File.Exists(directory) || (Directory.Exists(directory) && Directory.EnumerateFileSystemEntries(directory).Any()))
            throw new IOException("The output directory must be new or empty; existing files will not be overwritten.");
    }
}
