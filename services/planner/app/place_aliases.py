"""Place names in Chinese that travelers type, mapped to the English names the code rules know.

The model reads Chinese fine, but it echoes the place in Chinese ("夏威夷" beside HNL), and the
code rules match English names and aliases. Only places already in the English tables are listed;
the message is augmented, never replaced, so the model and the clarification reply still see the
traveler's words.
"""
import re

CHINESE_PLACES: dict[str, str] = {
    "夏威夷": "Hawaii", "檀香山": "Honolulu", "火奴鲁鲁": "Honolulu", "欧胡岛": "Oahu", "欧胡": "Oahu",
    "毛伊岛": "Maui", "毛伊": "Maui", "大岛": "Big Island", "可爱岛": "Kauai", "考艾岛": "Kauai", "科纳": "Kona",
    "湾区": "Bay Area", "旧金山": "San Francisco", "三藩市": "San Francisco", "圣何塞": "San Jose", "圣荷西": "San Jose",
    "奥克兰": "Oakland", "洛杉矶": "Los Angeles", "尔湾": "Irvine", "橙县": "Orange County", "圣地亚哥": "San Diego",
    "圣迭戈": "San Diego", "拉斯维加斯": "Las Vegas", "拉斯维加": "Las Vegas", "维加斯": "Vegas", "西雅图": "Seattle",
    "波特兰": "Portland", "温哥华": "Vancouver", "丹佛": "Denver", "凤凰城": "Phoenix", "奥斯汀": "Austin",
    "达拉斯": "Dallas", "休斯顿": "Houston", "芝加哥": "Chicago", "纽约": "New York", "曼哈顿": "Manhattan",
    "波士顿": "Boston", "华盛顿": "Washington DC", "迈阿密": "Miami", "奥兰多": "Orlando", "亚特兰大": "Atlanta",
    "佛罗里达": "Florida", "加州": "California", "加利福尼亚": "California", "德州": "Texas", "德克萨斯": "Texas",
    "内华达": "Nevada", "亚利桑那": "Arizona", "科罗拉多": "Colorado", "坎昆": "Cancun", "墨西哥": "Mexico",
    "东京": "Tokyo", "成田": "Narita", "羽田": "Haneda", "大阪": "Osaka", "日本": "Japan", "首尔": "Seoul",
    "韩国": "South Korea", "台北": "Taipei", "香港": "Hong Kong", "新加坡": "Singapore", "曼谷": "Bangkok",
    "泰国": "Thailand", "巴厘岛": "Bali", "伦敦": "London", "希思罗": "Heathrow", "巴黎": "Paris", "罗马": "Rome",
    "意大利": "Italy", "法国": "France", "英国": "United Kingdom", "西班牙": "Spain", "巴塞罗那": "Barcelona",
    "马德里": "Madrid", "里斯本": "Lisbon", "葡萄牙": "Portugal", "德国": "Germany", "法兰克福": "Frankfurt",
    "阿姆斯特丹": "Amsterdam", "欧洲": "Europe", "加拿大": "Canada", "多伦多": "Toronto", "澳大利亚": "Australia",
    "悉尼": "Sydney", "墨尔本": "Melbourne", "新西兰": "New Zealand", "奥克兰市": "Auckland",
}
# Longest names first, so "欧胡岛" wins over "欧胡" and "奥克兰市" over "奥克兰".
_ORDERED = sorted(CHINESE_PLACES, key=len, reverse=True)


def english_names(text: str) -> list[str]:
    """English names for the Chinese place names a text contains, in order of appearance."""
    found = []
    remaining = text
    for name in _ORDERED:
        if name in remaining:
            found.append((text.index(name), CHINESE_PLACES[name]))
            remaining = remaining.replace(name, " ")
    return [english for _, english in sorted(found)]


MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
MONTH_PART_ZH = re.compile(r"(\d{1,2})\s*月\s*(初|上旬|中旬|中|下旬|底|末)")
NUMERALS_ZH = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
LENGTH_ZH = re.compile(r"(\d{1,2}|[一两二三四五六七八九十])\s*个?\s*(晚|天|星期|周)")


def english_phrases(text: str) -> list[str]:
    """English date and length phrases for Chinese ones: "12月初" -> "early December", "三晚" -> "3 nights"."""
    phrases = []
    for month, part in MONTH_PART_ZH.findall(text):
        if 1 <= int(month) <= 12:
            word = {"初": "early", "上旬": "early", "中旬": "mid", "中": "mid", "下旬": "late", "底": "late", "末": "late"}[part]
            phrases.append(f"{word} {MONTHS_EN[int(month) - 1]}")
    for count, unit in LENGTH_ZH.findall(text):
        number = int(count) if count.isdigit() else NUMERALS_ZH[count]
        phrases.append(f"{number} {({'晚': 'nights', '天': 'days'}).get(unit, 'weeks')}")
    return phrases


def with_english_places(message: str) -> str:
    """The message followed by the English names and phrases for the Chinese ones it contains."""
    extra = [*english_names(message), *english_phrases(message)]
    # Separated so that "early December" and "3 nights" never read as the date "December 3".
    return f"{message}; {'; '.join(extra)}" if extra else message


def english_place(place: str | None) -> str | None:
    """A model place written in Chinese, in English when it is one known place; otherwise unchanged."""
    if not place or not re.search(r"[一-鿿]", place):
        return place
    names = english_names(place)
    return names[0] if len(names) == 1 else place
