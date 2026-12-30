# mini-xtract model card

Created: 2026-12-30T01:16:00+00:00 · trainer: training/train.py · data: `data/features`

| head | rows | positives | sites | features | trees | OOF AUC | OOF F1 | export diff |
|---|---|---|---|---|---|---|---|---|
| body | 4821 | 2550 | 6 | 156 | 91 | 0.787 | 0.567 | 0.0e+00 |
| container | 10445 | 82 | 6 | 76 | 187 | 0.995 | 0.899 | 0.0e+00 |
| title | 441 | 132 | 7 | 39 | 156 | 0.983 | 0.872 | 0.0e+00 |
| author | 169 | 70 | 7 | 43 | 161 | 0.978 | 0.876 | 0.0e+00 |
| date | 260 | 131 | 7 | 38 | 100 | 0.903 | 0.699 | 0.0e+00 |
| page | 70 | 63 | 8 | 33 | 157 | 0.805 | 0.969 | 0.0e+00 |

## Top features per head
- **body**: `dup_ratio`, `w10_words_log`, `chars_per_word`, `n_blocks_log`, `chars_log`, `p_words_log`, `upper_ratio`, `anc_chrome_count`, `w3_link_frac`, `lang_fa`
- **container**: `words_frac_doc`, `n_p_log`, `words_log`, `frac_sentence_end`, `longest_words_log`, `mean_words_log`, `link_density`, `cls_content_text`, `in_article`, `words_frac_parent`
- **title**: `src_h2`, `in_og_title`, `title_case_ratio`, `len_log`, `pos_norm`, `latin_ratio`, `n_words_log`, `visible`, `cjk_ratio`, `src_og_title`
- **author**: `visible`, `src_jsonld_person`, `len_log`, `pos_norm`, `n_sources_log`, `src_jsonld_org`, `latin_ratio`, `in_aside`, `src_meta_author`, `n_authors_log`
- **date**: `eq_other_count_log`, `pos_norm`, `in_main`, `len_log`, `src_jsonld_datePublished`, `src_visible_text`, `src_meta_published`, `text_len_log`, `n_words_log`, `n_sources_log`
- **page**: `og_article`, `n_headings_log`, `jsonld_article`, `doc_cjk_ratio`, `n_blocks_log`, `mean_words_long`, `longest_words_log`, `lang_fa`, `doc_words_log`, `longest_frac`
