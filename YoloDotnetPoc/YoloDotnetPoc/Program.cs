using System.Text.Json;
using System.Text.Json.Serialization;
using Nadam.YoloDotnet.ClothingExtraction;
using Nadam.YoloDotnet.Inference;

var inferenceCommand = args.Length == 3 && args[0] is "detect" or "pose" or "classify";
var extractionCommand = args.Length == 4 && args[0] == "extract";
if (!inferenceCommand && !extractionCommand)
{
    Console.Error.WriteLine("Usage: YoloDotnetPoc <detect|pose|classify> <model.onnx> <image>");
    Console.Error.WriteLine("       YoloDotnetPoc extract <coco17-pose-model.onnx> <image> <new-or-empty-output-directory>");
    return 1;
}

try
{
    object results;
    switch (args[0])
    {
        case "extract":
            using (var estimator = new PoseEstimator(args[1]))
                results = new ClothingExtractionService(estimator, PoseKeyPointLayout.Coco17)
                    .Extract(args[2], args[3]);
            break;
        case "detect":
            using (var detector = new ObjectDetector(args[1]))
                results = detector.Detect(args[2]);
            break;
        case "pose":
            using (var estimator = new PoseEstimator(args[1]))
                results = estimator.Estimate(args[2]);
            break;
        default:
            using (var classifier = new ImageClassifier(args[1]))
                results = classifier.Classify(args[2]);
            break;
    }

    Console.WriteLine(JsonSerializer.Serialize(results, new JsonSerializerOptions
    {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() }
    }));
    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}
