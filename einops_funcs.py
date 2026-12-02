"""مولّد تلقائياً — مكتبة einops لـ APL.

عمليات الموترات المرنة.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية einops، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

EINOPS_FUNCS = {
    "اينوبس_اري_ابي_اسنومبي": "einops.array_api.asnumpy",
    "اينوبس_اري_ابي_باك": "einops.array_api.pack",
    "اينوبس_اري_ابي_ريدوك": "einops.array_api.reduce",
    "اينوبس_اري_ابي_ريرانج": "einops.array_api.rearrange",
    "اينوبس_اري_ابي_كرر": "einops.array_api.repeat",
    "اينوبس_اري_ابي_ونباك": "einops.array_api.unpack",
    "اينوبس_بارسينج_انونيماوس_اكسيس": "einops.parsing.AnonymousAxis",
    "اينوبس_بارسينج_بارسيد_يكسبريسيون": "einops.parsing.ParsedExpression",
    "اينوبس_بارسينج_بارسيد_يكسبريسيون_تشيك_اكسيس_اسم": "einops.parsing.ParsedExpression.check_axis_name",
    "اينوبس_بارسينج_بارسيد_يكسبريسيون_تشيك_اكسيس_اسم_ريتورن_ريسون": "einops.parsing.ParsedExpression.check_axis_name_return_reason",
    "اينوبس_بارسينج_بارسيد_يكسبريسيون_فلات_اكسيس_وردير": "einops.parsing.ParsedExpression.flat_axes_order",
    "اينوبس_بارسينج_بارسيد_يكسبريسيون_يملك_كومبوسيد_اكسيس": "einops.parsing.ParsedExpression.has_composed_axes",
    "اينوبس_باكينج_باك": "einops.packing.pack",
    "اينوبس_باكينج_برود": "einops.packing.prod",
    "اينوبس_باكينج_ونباك": "einops.packing.unpack",
    "اينوبس_ليرس_تورتش_ريدوك": "einops.layers.torch.Reduce",
    "اينوبس_ليرس_تورتش_ريدوك_فوروارد": "einops.layers.torch.Reduce.forward",
    "اينوبس_ليرس_تورتش_ريرانج": "einops.layers.torch.Rearrange",
    "اينوبس_ليرس_تورتش_ريرانج_فوروارد": "einops.layers.torch.Rearrange.forward",
    "اينوبس_ليرس_تورتش_ين_ميكس": "einops.layers.torch.EinMix",
    "اينوبس_ليرس_تورتش_ين_ميكس_فوروارد": "einops.layers.torch.EinMix.forward",
    "اينوبس_ليرس_ريدوك_ميكسين": "einops.layers.ReduceMixin",
    "اينوبس_ليرس_ريدوك_ميكسين_مولتيريسيب": "einops.layers.ReduceMixin.multirecipe",
    "اينوبس_ليرس_ريرانج_ميكسين": "einops.layers.RearrangeMixin",
    "اينوبس_ليرس_ريرانج_ميكسين_مولتيريسيب": "einops.layers.RearrangeMixin.multirecipe",
    "اينوبس_ليرس_فلاكس_ريدوك": "einops.layers.flax.Reduce",
    "اينوبس_ليرس_فلاكس_ريدوك_سيتوب": "einops.layers.flax.Reduce.setup",
    "اينوبس_ليرس_فلاكس_ريرانج": "einops.layers.flax.Rearrange",
    "اينوبس_ليرس_فلاكس_ريرانج_سيتوب": "einops.layers.flax.Rearrange.setup",
    "اينوبس_ليرس_فلاكس_ين_ميكس": "einops.layers.flax.EinMix",
    "اينوبس_ليرس_فلاكس_ين_ميكس_سيتوب": "einops.layers.flax.EinMix.setup",
    "اينوبس_ينوبس_اسنومبي": "einops.einops.asnumpy",
    "اينوبس_ينوبس_بارس_شاب": "einops.einops.parse_shape",
    "اينوبس_ينوبس_ترانسفورم_ريسيب": "einops.einops.TransformRecipe",
    "اينوبس_ينوبس_خطأ": "einops.EinopsError",
    "اينوبس_ينوبس_ريدوك": "einops.einops.reduce",
    "اينوبس_ينوبس_ريرانج": "einops.einops.rearrange",
    "اينوبس_ينوبس_كرر": "einops.einops.repeat",
    "اينوبس_ينوبس_ينسوم": "einops.einops.einsum",
}

EINOPS_CONSTS = {
}

IMPORT_MODULES = ['einops', 'einops.array_api', 'einops.einops', 'einops.layers', 'einops.layers.flax', 'einops.layers.torch', 'einops.packing', 'einops.parsing']
IMPORT_CHECK = r"(?<![\w.])(?:einops)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

EINOPS_HELP = [
    "# einops - عمليات الموترات المرنة",
]

_EINOPS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _einops_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in EINOPS_CONSTS:
        return EINOPS_CONSTS[word]
    if word in EINOPS_FUNCS:
        return EINOPS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def EINOPS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _EINOPS_TOKEN.sub(_einops_replace, text)
