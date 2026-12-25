"""Fixed settings for the MTL benchmark, also used by the offline report."""

# Canonicalize CRLF to LF only for the CSVs. Pin the exact author binaries
# before the library's trusted four-array reader opens either pickle.
SOURCES = {
    "mnist": ("multi_mnist.pickle", "e71706ce952fe293d50ff1fc82a50ee3376b462490656290758f7bf4c14e48f9"),
    "fashion": ("multi_fashion.pickle", "68ffd87d0c7896f45a4eddb05cea0b55e476f18f0f428dd3542a3b22914b47b3"),
    "credit": ("credit/credit.csv", "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"),
    "adult": ("adult/adult.csv", "853d1f1432c831de8017897f0e90df6ebe4d6b0e5cff2087944fb57bdbe644e8"),
    "compas": ("compas/compas.csv", "d180e410066da845eceb452417fbf8b119633f05526bcb29ef2c5b546d8946c5"),
}
IMAGES = ("mnist", "fashion")
SEEDS = (0, 1, 2)
IMAGE_METHODS = ("ls", "mgda", "pcgrad")
PENALTIES = {"bce": 0., "dp_0.25": .25, "dp_1": 1.}
BATCH = 256
LR = .001
TABLE_METHODS = (*PENALTIES, "mgda", "pcgrad")
EPOCHS = {"image": 3, "tabular": 10}
SIZES = {"mnist": (120000, 20000), "fashion": (120000, 20000),
         "credit": (21000, 6000), "adult": (34188, 9769), "compas": (4319, 1235)}
