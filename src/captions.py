"""M1.4 - Build one text caption per product from its labels.

Example: colour=Navy Blue, gender=Men, usage=Casual, articleType=Tshirts, season=Summer
      -> "navy blue men casual t-shirt for summer"
"""
import pandas as pd

# Label names that read badly in a sentence -> nicer words.
# Only spelling/wording fixes; never anything specific to a test question (rule 5).
ARTICLE_RENAME = {
    "Tshirts": "t-shirt",
    "Lounge Tshirts": "lounge t-shirt",
}
COLOUR_RENAME = {
    "Multi": "multicolour",
}


def _clean(value):
    """Return the label as lowercase text, or '' if it is missing ('NA', empty, NaN)."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.upper() in {"", "NA", "NAN", "NONE"}:
        return ""
    return text


def build_caption(row):
    """Caption for one product (row = dict or pandas row).

    Order: colour, gender, usage, article type, 'for <season>'.
    Missing parts are simply left out, so every product still gets a caption.
    """
    colour = _clean(row.get("baseColour"))
    colour = COLOUR_RENAME.get(colour, colour)

    gender = _clean(row.get("gender"))
    usage = _clean(row.get("usage"))

    article = _clean(row.get("articleType"))
    article = ARTICLE_RENAME.get(article, article)

    season = _clean(row.get("season"))

    # Skip usage if the article type already contains it
    # (e.g. usage "Sports" + article "Sports Shoes" -> not "sports sports shoes";
    #  usage "Smart Casual" + article "Casual Shoes" -> not "smart casual casual shoes")
    if usage and set(usage.lower().split()) & set(article.lower().split()):
        usage = ""

    words = [colour, gender, usage, article]
    caption = " ".join(w for w in words if w)
    if season:
        caption += f" for {season}"
    return caption.lower().strip()


def build_captions(df):
    """Return a DataFrame with columns id, caption (one row per product)."""
    captions = df.apply(build_caption, axis=1)
    return pd.DataFrame({"id": df["id"].values, "caption": captions.values})
