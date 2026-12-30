"""Feature vectors for blocks, containers, metadata candidates and the page.

Every feature has a stable name; a trained model stores the names it needs so features can evolve
without silently mis-aligning. Regex flaggers carry English, Persian and Japanese vocabulary.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import regex as _rx

from .html import local
from .text import count_cjk, count_words, key as norm_key, script_counts

# ---------------------------------------------------------------- multilingual vocabulary
_CHROME = [
    ("comment", r"comment|disqus|reply|repl(y|ies)|discussion|thread|نظرات|دیدگاه|دیدگاه‌ها|کامنت|コメント|コメント欄|レス|返信"),
    ("nav", r"\bnav|menu|breadcrumb|top-?bar|site-?header|header-inner|منو|نوار|メニュー|ナビ|グローバル|パンくず|ヘッダー"),
    ("sidebar", r"sidebar|side-?bar|aside|widget|\brail\b|col-?(right|left)|サイドバー|側欄|右カラム|左カラム|ستون"),
    ("footer", r"footer|colophon|bottom-?bar|copyright|فوتر|پاورقی|کپی‌رایت|フッター|フット|コピーライト"),
    ("share", r"share|social|facebook|twitter|tweet|linkedin|whatsapp|telegram|instagram|print|bookmark|اشتراک|شبکه‌های اجتماعی|تلگرام|シェア|はてな|ブックマーク|ツイート|facebook|twitter|印刷"),
    ("subscribe", r"subscribe|newsletter|sign-?up|login|register|خبرنامه|عضویت|ورود|ثبت‌نام|購読|メルマガ|登録|ログイン"),
    ("related", r"related|recommend|popular|trending|read-?more|read-?next|more-?(from|stories|news)|you-?may|also-?(read|like)|most-?(read|viewed)|مطالب مرتبط|مرتبط|پیشنهاد|بیشتر بخوانید|همچنین بخوانید|خبرهای|پربازدید|جدیدترین|مطالب|おすすめ|関連|人気|新着|注目|ランキング|関連記事|新着記事|人気記事|次の記事|前の記事|記事一覧|もっと見る"),
    ("promo", r"\bad(s|-|vert|$)|advert|promo|sponsor|banner|تبلیغ|آگهی|تبلیغات|スポンサー|広告|sponsor|pr-"),
    ("author", r"author|byline|writer|reporter|journalist|نویسنده|مترجم|گزارش|گذارش|پدیدآورنده|筆者|書いた人|作者|ライター|記者|byline"),
    ("date", r"\bdate|time|pubdate|publish|timestamp|تاریخ|زمان|公開|投稿日|更新日|日付|時刻|clock"),
    ("tagcat", r"\btags?\b|categor|label|keywords|برچسب|دسته|بخش|カテゴリ|タグ|ラベル|keywords"),
    ("cookie", r"cookie|consent|gdpr|privacy|کوکی|クッキー"),
    ("pager", r"pag(ination|er)|\bpager\b|\bnext\b|\bprev|صفحه بعد|صفحه قبل|前へ|次へ|ページ|pager"),
    ("hidden", r"hidden|invisible|collapse|accordion|tab-?panel|dropdown|modal|popup|overlay"),
    ("search", r"search|جستجو|検索|searchbox"),
]
_CHROME_RX = [(n, _rx.compile(p, _rx.I)) for n, p in _CHROME]
_CONTENT = [
    ("entry", r"entry-?(content|body|text)|post-?(content|body|text)|article-?(body|content|text)|story-?(body|text)|rich-?text|markdown|prose|content-?(body|text)|main-?(content|text)|body-?(content|text)|news-?(body|text)|text-?(content|body)|متن خبر|متن مقاله|بدنه|محتوا|本文|記事本文|articlebody"),
    ("article", r"\barticle|\bpost\b|\bstory\b|\bentry\b|\bblog\b|\bnews\b|مقاله|خبر|پست|ニュース|記事"),
    ("text", r"\btext\b|\bcontent\b|\bbody\b|متن"),
]
_CONTENT_RX = [(n, _rx.compile(p, _rx.I)) for n, p in _CONTENT]

# boilerplate lines (whole-line patterns per language)
_BOILER_EN = _rx.compile(r"^(related (posts|articles|news)|read (more|next)|you may (also )?like|share this|leave a (comment|reply)|click here|advertisement|sponsored|subscribe to our|sign up for|follow us|all rights reserved|copyright ©|© \d{4}|tags?:?|categories:?|posted (by|on)|filed under|this (entry|post) was|previous (post|article|entry)|next (post|article|entry)|comments \(\d+\)|no comments|\d+ comments?|print (this|article)|email this|save (this|article)|bookmark( the)? permalink)\b", _rx.I)
_BOILER_FA = _rx.compile(r"^(مطالب مرتبط|پیشنهاد ما|همچنین بخوانید|بیشتر بخوانید|مطالب بیشتر|نظرات|دیدگاه‌ها|کامنت‌ها|نظر شما|ارسال نظر|برچسب‌ها|کلمات کلیدی|واژه‌های کلیدی|دسته‌بندی|موضوعات|پربازدیدترین|پر بازدیدترین|جدیدترین خبرها|آخرین اخبار|اخبار مرتبط|خبرهای مرتبط|لینک کوتاه|کد خبر|تاریخ انتشار|زمان انتشار|نویسنده|گزارش|مترجم|منبع|تبلیغات|آگهی|سایر منابع|اشتراک‌گذاری|نشان‌کننده‌ها|بخش نظرات|نظرات شما|ثبت نظر|صفحه بعد|صفحه قبل|بازگشت|ارسال به|چاپ|تلگرام|توئیتر|فیسبوک|اینستاگرام|وایبر|واتساپ|لایک|ذخیره|مطالب پیشنهادی|بیشتر بخوانید|خبرگزاری .*|عکس: .*|ویدیو: .*|تگ‌ها|هشتگ‌ها|یادداشت‌ها|گزارش‌ها|اخبار|صفحه اصلی|تماس با ما|درباره ما|تبلیغات و اطلاعیه‌ها|پیوندها|کپی‌رایت|تمامی حقوق|حق نشر)")
_BOILER_JA = _rx.compile(r"^(関連記事|関連リンク|関連ニュース|おすすめ記事|おすすめ|人気記事|新着記事|新着情報|注目記事|記事一覧|一覧|もっと見る|続きを読む|この記事を書いた人|書いた人|筆者|プロフィール|カテゴリー?|タグ|コメント|コメントを書く|コメントを残す|コメントする|广告|広告|PR|スポンサーリンク|スポンサードリンク|Sponsored|シェア|bookmark|はてなブックマーク|ツイート|いいね！?|フォロー|次の記事|前の記事|次へ|前へ|ページ|トップページ|ホーム|最新記事|ランキング|ニュース一覧|新着順|編集部|記者|更新日|公開日|投稿日|最終更新|出典|引用元|関連まとめ|まとめ|写真|画像|イラスト|資料|参考|参考文献|このページを共有する|この記事をシェア|SNSで共有|書いた人一覧|他の記事も読む|あわせて読みたい|あなたへのおすすめ|アクセスランキング|ランキング一覧|注目キーワード|ランキングを見る|もっと見る|すべて見る|一覧を見る|過去記事|カテゴリから探す|タグから探す|アプリで読む|アプリで見る|購読する|登録|メールマガジン|公式サイト|フォローする|最新のニュース|新着情報一覧|新着記事一覧|人気ランキング|アクセスランキング|もっと読む|続きはこちら|詳細はこちら|関連する記事|関連キーワード)")
_PRICE = _rx.compile(r"[\p{Sc}]\s?\d|\d\s?[\p{Sc}]|\d{1,3}(,\d{3})+\s?(円|ドル|원|元|تومان|ریال|دلار)|\d+\s?(تومان|ریال|دلار|円|ドル|원)")

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_SENT_END = _rx.compile(r"[.!?。！？…)»”’]\s*$|[.!؟。！？][\])」』]*\s*$")
_CJK_PUNCT = _rx.compile(r"[、。「」『』（）！？，；：]")
_UPPER = _rx.compile(r"[A-Z]")
_LATIN = _rx.compile(r"[A-Za-z]")
_HAN = _rx.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_KANA = _rx.compile(r"[\u3040-\u30ff]")
_AR = _rx.compile(r"[\u0600-\u06ff]")


def _log(x):
    return math.log1p(max(0.0, float(x)))


def class_flags(cls: str) -> dict:
    return {n: bool(rx.search(cls)) for n, rx in _CHROME_RX}


def content_flags(cls: str) -> dict:
    return {n: bool(rx.search(cls)) for n, rx in _CONTENT_RX}


def _text_feats(f: dict, text: str, prefix: str = ""):
    n = len(text)
    lat, ar, han, kana, cyr = script_counts(text)
    letters = max(1, lat + ar + han + kana + cyr)
    f[prefix + "latin_ratio"] = lat / letters
    f[prefix + "arabic_ratio"] = ar / letters
    f[prefix + "han_ratio"] = han / letters
    f[prefix + "kana_ratio"] = kana / letters
    f[prefix + "upper_ratio"] = len(_UPPER.findall(text)) / max(1, lat)
    f[prefix + "digit_ratio"] = sum(ch.isdigit() for ch in text) / max(1, n)
    f[prefix + "punct_ratio"] = len(_rx.findall(r"[.,;:!?،。、！？；：]", text)) / max(1, n)
    f[prefix + "cjk_punct_ratio"] = len(_CJK_PUNCT.findall(text)) / max(1, n)
    f[prefix + "ends_sentence"] = 1.0 if _SENT_END.search(text.strip()) else 0.0
    f[prefix + "has_zwj"] = 1.0 if "\u200c" in text else 0.0


class PageContext:
    """Document-level statistics shared by all feature functions."""

    def __init__(self, page, blocks, lang: str):
        self.page = page
        self.blocks = blocks
        self.lang = lang
        self.n = len(blocks)
        self.words = [b.words for b in blocks]
        self.total_words = max(1, sum(self.words))
        self.total_link_words = max(0, sum(b.link_words for b in blocks))
        all_text = " ".join(b.text for b in blocks)
        self.doc_chars = max(1, len(all_text))
        self.doc_cjk_ratio = count_cjk(all_text) / self.doc_chars
        self.doc_ar_ratio = len(_AR.findall(all_text)) / self.doc_chars
        self.h1_idx = next((b.idx for b in blocks if b.heading_level == 1), -1)
        self.first_p_idx = next((b.idx for b in blocks if b.tag == "p"), -1)
        keys = Counter(norm_key(b.text) for b in blocks if b.words >= 3)
        self.dup = [keys.get(norm_key(b.text), 0) for b in blocks]
        self.og_title_key = norm_key(page.meta_first("og:title"))
        self.title_key = norm_key(page.title_text)
        self.site_key = norm_key(page.site_name)
        self.desc_key = norm_key(page.meta_first(*("description", "og:description", "twitter:description")))
        self.title_keys = {k for k in (self.og_title_key, self.title_key) if k}
        self.jsonld_article_types = 0
        for d in page.jsonld:
            t = d.get("@type")
            types = t if isinstance(t, list) else [t]
            for tt in types:
                if isinstance(tt, str) and tt.lower() in {"article", "newsarticle", "blogposting", "reportagenewsarticle",
                                                          "socialmediaposting", "liveblogposting", "discussionalertposting",
                                                          "satiricalarticle", "scholarlyarticle", "techarticle", "weblog"}:
                    self.jsonld_article_types += 1
        self.n_meta_dates = sum(len(v) for k, v in page.meta.items() if k in _META_DATE_KEYS)
        self.n_meta_authors = sum(len(v) for k, v in page.meta.items() if k in _META_AUTHOR_KEYS)


_META_DATE_KEYS = {"article:published_time", "datepublished", "publishdate", "pubdate", "dc.date", "dcterms.issued",
                   "datecreated", "parsely-pub-date", "sailthru.date", "article.published", "publication_date",
                   "publish_date", "date_published", "dateposted", "date_publication", "date.publication"}
_META_AUTHOR_KEYS = {"author", "authors", "article:author", "dc.creator", "dcterms.creator", "parsely-author",
                     "sailthru.author", "citation_author", "twitter:creator", "bmon:author", "author_name", "written_by"}


def block_features(ctx: PageContext):
    """Return (names, rows) for all blocks."""
    blocks, n = ctx.blocks, ctx.n
    rows = []
    wl = ctx.words
    by_parent: dict = defaultdict(list)
    for x in blocks:
        by_parent[id(x.parent)].append(x)
    for b in blocks:
        f: dict = {}
        words = b.words
        ld = b.link_density
        f["words_log"] = _log(words)
        f["chars_log"] = _log(len(b.text))
        f["chars_per_word"] = len(b.text) / max(1, words)
        f["link_density"] = ld
        f["link_density_sq"] = ld * ld
        f["links_log"] = _log(b.links)
        f["is_all_link"] = 1.0 if (words > 0 and ld >= 0.9) else 0.0
        f["unlinked_words_log"] = _log(words - b.link_words)
        f["newlines_log"] = _log(b.newlines)
        f["br_count_log"] = _log(b.br_count)
        f["n_images"] = float(len(b.images))
        _text_feats(f, b.text)
        t = b.tag
        for name in ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "td", "th", "blockquote", "pre", "figcaption", "dd",
                     "dt", "span", "a", "time", "caption", "div", "#inline", "#br"):
            f["tag_" + name.strip("#")] = 1.0 if t == name else 0.0
        f["is_heading"] = 1.0 if b.heading_level else 0.0
        f["heading_level_norm"] = b.heading_level / 6.0
        for k, v in b.flags.items():
            f["ctx_" + k] = 1.0 if v else 0.0
        f["hidden"] = 1.0 if b.hidden else 0.0
        f["depth_log"] = _log(b.depth)
        ip = b.itemprop.lower()
        f["itemprop_text"] = 1.0 if ip in ("text", "articlebody", "description", "article") else 0.0
        f["has_itemprop"] = 1.0 if ip else 0.0
        cf = class_flags(b.cls)
        for k, v in cf.items():
            f["cls_" + k] = 1.0 if v else 0.0
        kf = content_flags(b.cls)
        for k, v in kf.items():
            f["cls_content_" + k] = 1.0 if v else 0.0
        # ancestors
        anc_flags = [class_flags(c) for c in b.ancestors_cls]
        f["anc_chrome_count"] = float(sum(1 for a in anc_flags if any(a.values())))
        for k in ("comment", "nav", "sidebar", "footer", "share", "related", "promo", "hidden", "author", "date"):
            f["anc_" + k] = 1.0 if any(a.get(k) for a in anc_flags) else 0.0
        anc_content = [content_flags(c) for c in b.ancestors_cls]
        for k in ("entry", "article", "text"):
            f["anc_content_" + k] = 1.0 if any(a.get(k) for a in anc_content) else 0.0
        # parent / grandparent aggregates
        p = b.parent
        gp = p.getparent() if p is not None else None
        sib = by_parent.get(id(p), [b])
        p_words = max(1, sum(x.words for x in sib))
        f["p_words_log"] = _log(p_words)
        f["p_blocks_log"] = _log(len(sib))
        f["p_link_density"] = sum(x.link_words for x in sib) / p_words
        f["p_frac"] = words / p_words
        f["is_longest_in_parent"] = 1.0 if words >= max((x.words for x in sib), default=0) and words > 0 else 0.0
        if gp is not None:
            gsib = by_parent.get(id(gp), [b])
            gp_words = max(1, sum(x.words for x in gsib))
            f["gp_words_log"] = _log(gp_words)
            f["gp_blocks_log"] = _log(len(gsib))
            f["gp_link_density"] = sum(x.link_words for x in gsib) / gp_words
        else:
            f["gp_words_log"] = f["p_words_log"]
            f["gp_blocks_log"] = f["p_blocks_log"]
            f["gp_link_density"] = f["p_link_density"]
        # repeats: siblings of the parent's children sharing tag+class
        if p is not None:
            sig = Counter((x.tag, x.cls) for x in sib)
            f["same_sig_siblings_log"] = _log(sig.get((b.tag, b.cls), 0) - 1)
        else:
            f["same_sig_siblings_log"] = 0.0
        # position
        i = b.idx
        f["pos"] = i / max(1, n - 1) if n > 1 else 0.5
        f["from_start_log"] = _log(i)
        f["from_end_log"] = _log(n - 1 - i)
        f["dist_to_h1_norm"] = (i - ctx.h1_idx) / max(1, n) if ctx.h1_idx >= 0 else 0.0
        f["before_h1"] = 1.0 if (ctx.h1_idx >= 0 and i < ctx.h1_idx) else 0.0
        f["dist_to_first_p_norm"] = (i - ctx.first_p_idx) / max(1, n) if ctx.first_p_idx >= 0 else 0.0
        # neighbours
        for off, nm in ((-1, "prev"), (1, "next"), (-2, "prev2"), (2, "next2")):
            j = i + off
            if 0 <= j < n:
                o = blocks[j]
                f[nm + "_words_log"] = _log(o.words)
                f[nm + "_link_density"] = o.link_density
                f[nm + "_is_heading"] = 1.0 if o.heading_level else 0.0
                f[nm + "_same_parent"] = 1.0 if o.parent is b.parent else 0.0
            else:
                f[nm + "_words_log"] = 0.0
                f[nm + "_link_density"] = 1.0
                f[nm + "_is_heading"] = 0.0
                f[nm + "_same_parent"] = 0.0
        for w in (3, 10):
            lo, hi = max(0, i - w), min(n, i + w + 1)
            ww = sum(wl[lo:hi])
            lw = sum(blocks[j].link_words for j in range(lo, hi))
            f[f"w{w}_words_log"] = _log(ww)
            f[f"w{w}_link_frac"] = lw / max(1, ww)
            f[f"w{w}_unlinked_frac"] = 1.0 - lw / max(1, ww)
        # duplicates
        f["dup_count_log"] = _log(ctx.dup[i] - 1)
        f["dup_ratio"] = (ctx.dup[i] - 1) / max(1, n)
        # boilerplate vocabulary
        stripped = b.text.strip()
        f["vocab_boilerplate"] = 1.0 if (_BOILER_EN.match(stripped) or _BOILER_FA.match(stripped) or _BOILER_JA.match(stripped)) else 0.0
        f["short_linked"] = 1.0 if (words <= 4 and ld >= 0.5) else 0.0
        f["price_like"] = 1.0 if _PRICE.search(stripped) else 0.0
        # metadata alignment
        k = norm_key(b.text)
        f["eq_og_title"] = 1.0 if k and k == ctx.og_title_key else 0.0
        f["eq_title"] = 1.0 if k and k == ctx.title_key else 0.0
        f["eq_site_name"] = 1.0 if k and k == ctx.site_key else 0.0
        f["in_desc_start"] = 1.0 if (k and ctx.desc_key and len(k) > 20 and ctx.desc_key.startswith(k[:40])) else 0.0
        # document
        f["doc_words_log"] = _log(ctx.total_words)
        f["n_blocks_log"] = _log(n)
        f["doc_link_density"] = ctx.total_link_words / ctx.total_words
        f["doc_cjk_ratio"] = ctx.doc_cjk_ratio
        f["doc_ar_ratio"] = ctx.doc_ar_ratio
        f["doc_og_article"] = 1.0 if ctx.page.og_type in ("article", "blog") else 0.0
        f["doc_jsonld_article"] = 1.0 if ctx.jsonld_article_types else 0.0
        f["doc_has_h1"] = 1.0 if ctx.h1_idx >= 0 else 0.0
        f["doc_meta_dates"] = float(ctx.n_meta_dates > 0)
        f["doc_meta_authors"] = float(ctx.n_meta_authors > 0)
        f["lang_fa"] = 1.0 if ctx.lang == "fa" else 0.0
        f["lang_ja"] = 1.0 if ctx.lang == "ja" else 0.0
        f["dir_rtl"] = 1.0 if ctx.page.dir == "rtl" else 0.0
        rows.append(f)
    names = list(rows[0].keys()) if rows else []
    return names, rows


# ---------------------------------------------------------------- containers
def build_containers(blocks, body):
    """Return list of (element, [block indices]) for every ancestor element owning >=1 block."""
    by_el: dict = {}
    for b in blocks:
        el = b.elem
        chain = [el] + list(b.ancestors)
        for depth, a in enumerate(chain):
            if a is None:
                break
            by_el.setdefault(id(a), [a, []])[1].append(b.idx)
            if a is body:
                break
    out = [v for v in by_el.values() if v[0] is not None]
    return out


def container_features(ctx: PageContext, containers):
    blocks, n = ctx.blocks, ctx.n
    words = ctx.words
    rows = []
    cont_words = {id(el): sum(words[i] for i in idxs) for el, idxs in containers}
    for el, idxs in containers:
        f: dict = {}
        t = local(el.tag) or "div"
        for name in ("article", "main", "section", "div", "body", "td", "th", "blockquote", "li", "dd", "aside",
                     "form", "figure", "header", "footer", "nav", "table", "tr", "span", "a", "p", "ul", "ol", "dl"):
            f["ctag_" + name] = 1.0 if t == name else 0.0
        cls = _cls_of(el)
        cf = class_flags(cls)
        f["cls_chrome_count"] = float(sum(cf.values()))
        for k in ("sidebar", "nav", "footer", "comment", "related", "hidden", "author", "date"):
            f["cls_" + k] = 1.0 if cf.get(k) else 0.0
        kf = content_flags(cls)
        for k, v in kf.items():
            f["cls_content_" + k] = 1.0 if v else 0.0
        flags = _anc_flags(el)
        for k in ("in_article", "in_main", "in_nav", "in_footer", "in_header", "in_aside", "in_table", "in_form", "in_li"):
            f[k] = 1.0 if flags.get(k) else 0.0
        f["hidden"] = 1.0 if _hidden(el) else 0.0
        f["depth_log"] = _log(_depth(el))
        tot = sum(words[i] for i in idxs)
        lw = sum(blocks[i].link_words for i in idxs)
        longest = max((words[i] for i in idxs), default=0)
        f["n_blocks_log"] = _log(len(idxs))
        f["words_log"] = _log(tot)
        f["link_density"] = lw / max(1, tot)
        f["longest_words_log"] = _log(longest)
        f["longest_frac"] = longest / max(1, tot)
        f["n_p_log"] = _log(sum(1 for i in idxs if blocks[i].tag == "p"))
        f["n_headings_log"] = _log(sum(1 for i in idxs if blocks[i].heading_level))
        f["n_li_log"] = _log(sum(1 for i in idxs if blocks[i].tag == "li"))
        f["n_br_blocks_log"] = _log(sum(1 for i in idxs if blocks[i].tag == "#br"))
        f["n_images_log"] = _log(sum(len(blocks[i].images) for i in idxs))
        f["mean_words_log"] = _log(tot / max(1, len(idxs)))
        f["frac_sentence_end"] = sum(1 for i in idxs if _SENT_END.search(blocks[i].text.strip())) / max(1, len(idxs))
        f["frac_short"] = sum(1 for i in idxs if words[i] < 5) / max(1, len(idxs))
        first, last = min(idxs), max(idxs)
        f["first_pos"] = first / max(1, n - 1) if n > 1 else 0.0
        f["last_pos"] = last / max(1, n - 1) if n > 1 else 0.0
        f["span"] = (last - first + 1) / max(1, n)
        f["words_frac_doc"] = tot / ctx.total_words
        f["blocks_frac_doc"] = len(idxs) / max(1, n)
        f["contains_h1"] = 1.0 if ctx.h1_idx in idxs else 0.0
        f["contains_og_title"] = 1.0 if any(norm_key(blocks[i].text) == ctx.og_title_key for i in idxs[:3]) else 0.0
        f["is_first_block"] = 1.0 if first == 0 else 0.0
        p = el.getparent()
        if p is not None:
            sibs = [c for c in p if local(c.tag) not in (None, "script", "style")]
            sig = Counter((local(c.tag), _cls_of(c)) for c in sibs)
            f["same_sig_siblings_log"] = _log(sig.get((t, cls), 0) - 1)
            f["words_frac_parent"] = tot / max(1, cont_words.get(id(p), tot))
        else:
            f["same_sig_siblings_log"] = 0.0
            f["words_frac_parent"] = 1.0
        f["subtree_elements_log"] = _log(sum(1 for _ in el.iterdescendants()))
        f["text_density"] = _log(tot) - _log(sum(1 for _ in el.iterdescendants()))
        f["doc_words_log"] = _log(ctx.total_words)
        f["doc_cjk_ratio"] = ctx.doc_cjk_ratio
        f["lang_fa"] = 1.0 if ctx.lang == "fa" else 0.0
        f["lang_ja"] = 1.0 if ctx.lang == "ja" else 0.0
        rows.append(f)
    names = list(rows[0].keys()) if rows else []
    return names, rows


def _cls_of(el) -> str:
    parts = [el.get("class") or "", el.get("id") or "", el.get("role") or "", el.get("itemprop") or "",
             el.get("aria-label") or "", el.get("data-testid") or "", el.get("data-component") or ""]
    return " ".join(parts).lower()


def _anc_flags(el):
    flags = defaultdict(bool)
    p = el.getparent()
    while p is not None:
        t = local(p.tag)
        m = {"nav": "in_nav", "footer": "in_footer", "aside": "in_aside", "header": "in_header", "main": "in_main",
             "article": "in_article", "form": "in_form", "table": "in_table", "li": "in_li"}
        if t in m:
            flags[m[t]] = True
        p = p.getparent()
    return flags


def _depth(el):
    d = 0
    p = el.getparent()
    while p is not None:
        d += 1
        p = p.getparent()
    return d


def _hidden(el):
    from .html import is_hidden

    return is_hidden(el)
