# YOLO .NET inferencia

A `YoloDotnetPoc.Inference` .NET 10 könyvtár a YoloDotNet 4.2-t és a CPU execution providert használja. A modell betöltése egyszer történik; egy példány többször használható, majd `Dispose`-zal felszabadítandó. Egy példányt ne használjunk párhuzamosan. A modellek nincsenek becsomagolva a könyvtárba.

```csharp
using YoloDotnetPoc.Inference;

using var detector = new ObjectDetector(@"C:\models\detect.onnx");
var detections = detector.Detect(@"C:\images\image.jpg", confidence: 0.25, iou: 0.7);

using var estimator = new PoseEstimator(@"C:\models\pose.onnx");
var poses = estimator.Estimate(@"C:\images\image.jpg");

using var classifier = new ImageClassifier(@"C:\models\classify.onnx");
var classes = classifier.Classify(@"C:\images\image.jpg");
```

Az eredmények saját rekordok, SkiaSharp- vagy YoloDotNet-típusok nélkül. A `Box` bal, felső, jobb és alsó koordinátái, valamint a keypointok koordinátái az eredeti kép pixeleiben értendők; a koordináták nincsenek a kép határaihoz vágva. A keypointok a modell sorrendjében érkeznek. A classification eredménye legfeljebb öt, confidence szerint csökkenően rendezett osztály. A pose jelenleg kizárólag az `(x, y, confidence)` keypointformátumot támogatja; hiányzó vagy más `kpt_shape` esetén hibát jelez. A küszöbértékek 0 és 1 közöttiek. YOLO26 end-to-end detection esetén a modell végzi az utófeldolgozást, az IoU paramétert a YoloDotNet figyelmen kívül hagyja.

Az előfeldolgozás a YoloDotNet alapértelmezett arányos átméretezése és mintavételezése. Ez **nem azonos** az Ultralytics minden feladatának előfeldolgozásával: különösen classification esetén eltérő confidence-ek és top-5 sorrend várható. A `bus.jpg` képen például a YOLO11 classifier első találata mindkettőnél `minibus`, de a confidence YoloDotNet-tel kb. 0,29, a PyPoc `.pt` modelljével kb. 0,57. Pose esetén is eltérhet a találatok száma. Saját adatokon ellenőrizni kell a pontosságot és a küszöbértékeket.

## Modellkompatibilitás

A helyi `PyPoc\onnx-models\yolo11n-cls.onnx` és `yolo11n-pose.onnx` opset 18-as exportja ezen a gépen működött, noha a [YoloDotNet YOLO11-hez opset 17-et ajánl](https://github.com/NickSwardh/YoloDotNet#-onnx-model-export-requirements). Más exportok kompatibilitását külön ellenőrizni kell.

A meglévő `yolo26n.onnx` nyers `[1, 84, 8400]` kimenetű; a YoloDotNet YOLO26 detection modulja end-to-end `[1, N, 6]` kimenetet vár. A könyvtár az előbbit elutasítja, hogy ne adjon hibás találatokat. A kompatibilis `PyPoc\onnx-models\yolo26n-end2end.onnx` külön exportként készült, az eredeti fájl érintetlen. Ha újra szükség van rá, például a `repos` mappából, külön néven készíthető el:

```powershell
Copy-Item .\PyPoc\models\yolo26n.pt .\PyPoc\onnx-models\yolo26n-new.pt
.\PyPoc\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO(r'PyPoc\onnx-models\yolo26n-new.pt').export(format='onnx', opset=18, end2end=True, simplify=False)"
```

Az Ultralytics ezen verziója az `end2end` opciót elavultnak jelzi; későbbi verzióban az exportparamétereket ellenőrizni kell. Az elkészült `.onnx` fájl útvonalát kell megadni a detektornak.

A YoloDotNet MIT licencű, de az Ultralytics-modellekre külön licencfeltételek vonatkozhatnak; használat előtt ellenőrizni kell a modell licencét.

## Konzolos példa

```powershell
dotnet run --project .\YoloDotnetPoc\YoloDotnetPoc -- detect .\PyPoc\onnx-models\yolo26n-end2end.onnx .\PyPoc\testImages\bus.jpg
dotnet run --project .\YoloDotnetPoc\YoloDotnetPoc -- pose .\PyPoc\onnx-models\yolo11n-pose.onnx .\PyPoc\testImages\bus.jpg
dotnet run --project .\YoloDotnetPoc\YoloDotnetPoc -- classify .\PyPoc\onnx-models\yolo11n-cls.onnx .\PyPoc\testImages\bus.jpg
```

## Pose-alapú ruházati kivágások

A `YoloDotnetPoc.ClothingExtraction` .NET 10 könyvtár a pose keypointjai alapján személyenként felsőruházati, alsóruházati, bal és jobb cipőrégiót vág ki. Ez **heurisztikus régiókivágás, nem ruhafelismerés vagy szegmentálás**: a képeken háttér, bőr, más ruhadarab vagy másik személy is maradhat. Hosszú kabát, ruha és szoknya határát nem ismeri fel.

A `repos` mappából:

```powershell
dotnet run --project .\YoloDotnetPoc\YoloDotnetPoc -- extract .\PyPoc\onnx-models\yolo11n-pose.onnx .\PyPoc\testImages\bus.jpg .\clothing-output
```

A kimeneti mappának újnak vagy üresnek kell lennie; meglévő fájlokat nem ír felül. A kimenet:

- `person-000-UpperBody.png`, `person-000-LowerBody.png`, `person-000-LeftShoe.png`, `person-000-RightShoe.png`: csak az előállítható kivágások. A további személyek külön sorszámot kapnak; ez képen belüli index, nem követési azonosító. A bal és jobb a személy anatómiai oldala, nem a képernyő oldala.
- `diagnostic.png`: a tájoláshelyes bemenet megbízható pontokkal, személyenként és típusonként feliratozott régiókkal. Zöld: felsőruházat, narancs: alsóruházat, cián: bal cipő, magenta: jobb cipő.
- `result.json`: képméret, személyek, pose-eredmények, régiókoordináták, relatív fájlnevek és státuszok. Ugyanez a válasz a konzolra is kiíródik.

```csharp
using YoloDotnetPoc.ClothingExtraction;
using YoloDotnetPoc.Inference;

using var estimator = new PoseEstimator(@"C:\models\yolo11n-pose.onnx");
var service = new ClothingExtractionService(estimator, PoseKeyPointLayout.Coco17,
    new ClothingExtractionOptions
    {
        PoseConfidence = 0.25,
        PoseIou = 0.7,
        KeyPointConfidence = 0.5,
        MinimumCropSize = 16
    });
var result = service.Extract(@"C:\images\person.jpg", @"C:\output\person-001");
```

A `Coco17` megadása a hívó **explicit nyilatkozata a modell pontsorrendjéről**, nem automatikus felismerés. Kizárólag COCO-17 szemantikájú, `person` címkéjű pose modell használható; a pontszámot és a címkét a könyvtár ellenőrzi, de 17 koordinátából nem tudja igazolni a pontok jelentését. A meglévő `yolo11n-pose.onnx` erre alkalmas. A fő pontindexek: vállak 5/6, könyökök 7/8, csípők 11/12, térdek 13/14, bokák 15/16.

A felső régióhoz mindkét váll és csípő szükséges, a megbízható könyökök opcionálisan bővítik. A ráhagyás oldalirányban a váll-/csípőszélesség 15%-a, felül/alul a törzshossz 18%/12%-a. Az alsó régió mindkét csípőt, térdet és bokát igényli; a ráhagyás a csípőszélesség és lábhossz arányos kombinációjából származik. A törzs és az alsó régió szándékosan átfedhet. A cipőhöz az adott térd és boka kell: a keresőnégyzet közepe a bokától a lábszár folytatásában 15%-kal eltolva, féloldala a lábszárhossz 40%-a. Sarok és lábujj hiányában ez különösen bizonytalan becslés. Az algoritmus a pontok geometriájára, nem képharmadolásra épít, de ülő, takart vagy szélsőséges pózban nem garantál ruhahatárokat. A ráhagyások kezdeti, saját képeken kalibrálandó heurisztikák.

Régiónként `Produced`, `InsufficientKeypoints` vagy `TooSmall` státusz érkezik. Hiányzó/null vagy küszöb alatti keypoint confidence nem használható; hiányzó támpontot nem helyettesít kép-/személymagasságból számított találgatás. A képhatárokhoz vágás után mindkét méretnek el kell érnie a `MinimumCropSize` értékét. Az `IsClipped` a képszélen levágást jelzi, a számolt régiók `IsEstimated` értéke igaz. A `UsedKeyPointIndices` és `MinimumKeyPointConfidence` a felhasznált támpontokat és azok legkisebb confidence-ét mutatja, **nem a ruházat felismerési valószínűségét**. Sikertelen régióhoz nincs képfájl. Személy nélküli képnél a felső szintű státusz `NoPeopleDetected`, a diagnosztikai kép és a JSON ekkor is elkészül.

A szolgáltatás a JPEG/EXIF tájolást, a tükrözéseket is beleértve, **inferencia előtt normalizálja**. A válasz minden koordinátája a tájoláshelyes kép pixeleire vonatkozik; 90 fokos forgatásnál a szélesség és magasság felcserélődik. A kivágások és a diagnosztika ugyanebből a képből készülnek. Legfeljebb 40 megapixeles, teljesen dekódolható képek támogatottak. A PNG-k eredeti felbontású, átméretezés és háttéreltávolítás nélküli kivágások.

A szolgáltatás szinkron, az átadott `IPoseEstimator` élettartama a hívóé. Ugyanazt a modellpéldányt ne használjuk párhuzamosan. A `PoseEstimator.Estimate(Stream, ...)` az aktuális pozícióból olvas, a streamet nyitva hagyja; önmagában nem normalizál tájolást. A szolgáltatás a normalizált képet memóriabeli PNG-ként adja át neki. I/O-, kép- vagy modellhiba kivételt eredményez. A `result.json` csak a képek sikeres kiírása után készül; írási hiba után részleges fájlok maradhatnak, újrapróbáláskor új/üres mappa kell.

A geometriai és képfeldolgozási tesztek modell nélkül is futnak:

```powershell
dotnet test .\YoloDotnetPoc\YoloDotnetPoc.ClothingExtraction.Tests\YoloDotnetPoc.ClothingExtraction.Tests.csproj
```

Valós használat előtt reprezentatív, kézzel jelölt képeken külön mérendő a ruházat lefedettsége, az idegen képtartalom aránya és az elutasított régiók gyakorisága. Pixelpontos kivágáshoz később külön ruhaszegmentáló/human-parsing modell szükséges.

## Integrációs tesztek

A tesztek a fenti modelleket és a `bus.jpg` képet igénylik; az útvonalak szándékosan nincsenek beégetve:

```powershell
$env:YOLO_TEST_DETECTION_MODEL = (Resolve-Path .\PyPoc\onnx-models\yolo26n-end2end.onnx).Path
$env:YOLO_TEST_RAW_DETECTION_MODEL = (Resolve-Path .\PyPoc\onnx-models\yolo26n.onnx).Path
$env:YOLO_TEST_POSE_MODEL = (Resolve-Path .\PyPoc\onnx-models\yolo11n-pose.onnx).Path
$env:YOLO_TEST_CLASSIFICATION_MODEL = (Resolve-Path .\PyPoc\onnx-models\yolo11n-cls.onnx).Path
$env:YOLO_TEST_IMAGE = (Resolve-Path .\PyPoc\testImages\bus.jpg).Path
dotnet test .\YoloDotnetPoc\YoloDotnetPoc.slnx
```

## Embedding tárolás és keresés

A `YoloDotnetPoc.EmbeddingStorage` könyvtár a `Microsoft.Data.Sqlite` és a **pre-release** sqlite-vec csomagot használja. Az adatbázist megnyitáskor memóriába másolja; a módosítások és a keresés ott történnek. Az adatbázisfájlt kizárólag a `Persist()` írja ki SQLite backup segítségével. A `Dispose()` nem ment. Ha a fájl nem létezik, üres tárral indul, és a fájl csak mentéskor jön létre. A mentés és a fájlbetöltés szinkron.

```csharp
using YoloDotnetPoc.EmbeddingStorage;

using var store = new EmbeddingStore(@"C:\data\embeddings.db");
float[] vector = GetEmbedding(); // pontosan 512 float érték
var id = Guid.NewGuid();
store.Upsert(new Embedding(id, vector, "image.jpg"));

var matches = store.Search(vector, DistanceMetric.Cosine, limit: 10);
foreach (var match in matches)
    Console.WriteLine($"{match.Embedding.FileName}: {match.Distance}");

store.Persist();
```

`Get(id)`, `GetAll()` és `Delete(id)` is rendelkezésre áll. Az `Upsert` azonos ID esetén cserél. A keresés a nem mentett változásokat is látja. A `Search` koszinusz-, euklideszi (`Euclidean`, L2) és Manhattan- (`Manhattan`, L1) távolságot támogat. A kisebb távolság a közelebbi találat; egyenlő távolságnál ID szerint rendez. Üres táron üres listát ad vissza.

Mind a tárolt, mind a keresővektornak pontosan 512 véges `float` értéket kell tartalmaznia. Nullvektor tárolható és L1/L2 keresésben használható; koszinuszkeresésnél viszont a keresővektor és a tárolt vektorok egyike sem lehet nullvektor, különben a keresés kivételt dob. Szélsőséges nagyságú értékeknél a sqlite-vec float32 számításainak pontossága romolhat; nem véges távolság esetén hiba keletkezik.

A megoldás egyetlen íróval számol: több, azonos fájlt használó példány változásai nem egyesülnek, az utolsó mentés felülírhatja az előzőt. Az adatbázisfájl legyen megbízható eredetű; idegen SQLite-fájlt a könyvtár nem ír felül. A csomag jelenlegi natív sqlite-vec binárisai Windows x64, Linux x64/arm64 és macOS x64/arm64 platformokra érhetők el.

A keresés sqlite-vec skalárfüggvényekkel végzett **pontos teljes bejárás**, nem ANN-index. 100–200 ezer vektornál számolni kell a memóriahasználattal és a teljes adatbázis mentésének idejével. Egy helyi, 100 000 véletlen 512 dimenziós vektoros próba során a top-10 keresés kb. 195–237 ms, a mentés 2,29 s, a fájl 397 MiB és a folyamat munkakészlete kb. 509 MiB volt; ezek nem általános teljesítménygaranciák.

Az embedding tesztek külön, modellfájlok nélkül futtathatók:

```powershell
dotnet test .\YoloDotnetPoc\YoloDotnetPoc.EmbeddingStorage.Tests\YoloDotnetPoc.EmbeddingStorage.Tests.csproj
```
