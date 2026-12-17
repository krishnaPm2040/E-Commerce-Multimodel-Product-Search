
"""app/theme.py - Lookbook Search premium plum and coral theme."""

import gradio as gr


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.rose,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.zinc,
    radius_size=gr.themes.sizes.radius_lg,
    font=[
        gr.themes.GoogleFont("Instrument Sans"),
        "Arial",
        "sans-serif",
    ],
).set(
    body_background_fill="#171419",
    body_text_color="#F7F2F7",
    background_fill_primary="#171419",
    background_fill_secondary="#211B24",
    block_background_fill="#211B24",
    block_border_color="#382D3D",
    block_border_width="1px",
    input_background_fill="#FFFFFF",
    input_border_color="#E8DFE9",
    input_placeholder_color="#8C8490",
    button_primary_background_fill="#FF5A4E",
    button_primary_background_fill_hover="#E8483D",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#332A37",
    button_secondary_text_color="#F7F2F7",
)


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');

/* =========================================================
   GLOBAL
========================================================= */

:root {
    --plum: #3B1F4A;
    --plum-secondary: #55306A;
    --coral: #FF5A4E;
    --blush: #F6EEF2;
    --dark: #171419;
    --panel: #211B24;
    --text: #F7F2F7;
    --muted: #B8ADB9;
    --line: #3B303F;
}

.gradio-container {
    max-width: 1500px !important;
    margin: 0 auto !important;
    background: var(--dark) !important;
    color: var(--text) !important;
    font-family: 'Instrument Sans', Arial, sans-serif !important;
}

body {
    background: var(--dark) !important;
}

footer {
    display: none !important;
}

/* =========================================================
   HERO
========================================================= */

#hero {
    background:
        radial-gradient(
            ellipse at 82% 5%,
            #7A3F7E 0%,
            #55306A 38%,
            #3B1F4A 78%
        ) !important;

    border: none !important;
    border-radius: 0 0 22px 22px !important;
    padding: 22px clamp(18px, 3vw, 42px) 25px !important;
    color: #FFFFFF !important;
    gap: 14px !important;
}

.brand-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.brand-name {
    font-family: 'Instrument Serif', serif;
    font-size: 25px;
    color: #FFFFFF;
}

.brand-name span {
    color: #F7B7B4;
    font-style: italic;
}

.brand-caption {
    font-size: 10px;
    letter-spacing: 2px;
    color: #E9DCEB;
}

.hero-title {
    font-family: 'Instrument Serif', serif !important;
    font-size: clamp(34px, 4vw, 52px) !important;
    font-weight: 400 !important;
    line-height: 1.08 !important;
    color: #FFFFFF !important;
    margin: 8px 0 5px !important;
}

.hero-title em {
    color: #F7B7B4;
    font-weight: 400;
}

.hero-subtitle {
    color: #E4D8E7;
    font-size: 14px;
    margin: 0 0 13px;
}

.sample-heading {
    color: #F4EAF5;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: .08em;
    text-transform: uppercase;
    margin: 8px 0 7px;
}

/* =========================================================
   SAMPLE PRODUCT GALLERY
========================================================= */

#sample-gallery {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

#sample-gallery .grid-wrap {
    gap: 10px !important;
}

#sample-gallery .thumbnail-item {
    border: 1px solid rgba(255,255,255,.20) !important;
    border-radius: 12px !important;
    background: #F6EEF2 !important;
    overflow: hidden !important;
    transition: transform .18s ease, border-color .18s ease;
}

#sample-gallery .thumbnail-item:hover {
    transform: translateY(-3px);
    border-color: #FFB0A9 !important;
}

#sample-gallery img {
    object-fit: contain !important;
}

/* =========================================================
   TABS
========================================================= */

#hero .tab-nav {
    border-bottom: 1px solid rgba(255,255,255,.18) !important;
    margin-top: 8px !important;
}

#hero .tab-nav button {
    color: #F5EAF6 !important;
    border-radius: 999px !important;
}

#hero .tab-nav button.selected {
    background: rgba(255,255,255,.16) !important;
    border-color: rgba(255,255,255,.35) !important;
}

/* =========================================================
   SEARCH BAR
========================================================= */

#searchbar {
    background: #FFFFFF !important;
    border-radius: 999px !important;
    padding: 5px 6px 5px 17px !important;
    align-items: center !important;
    gap: 8px !important;
    border: 1px solid rgba(255,255,255,.55) !important;
}

#query-input,
#query-input textarea,
#query-input input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #211B24 !important;
    font-size: 16px !important;
}

#query-input textarea:focus,
#query-input input:focus {
    box-shadow: none !important;
    border: none !important;
}

#search-button {
    background: var(--coral) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    min-height: 46px !important;
    min-width: 105px !important;
    font-weight: 700 !important;
}

#search-button:hover,
#image-search-button:hover {
    background: #E8483D !important;
}

/* =========================================================
   EXAMPLE SEARCH CHIPS
========================================================= */

.example-row {
    gap: 8px !important;
    flex-wrap: wrap !important;
}

.example-chip {
    background: rgba(255,255,255,.08) !important;
    border: 1px solid rgba(255,255,255,.24) !important;
    border-radius: 999px !important;
    color: #FFFFFF !important;
    font-size: 12px !important;
    min-height: 32px !important;
    padding: 4px 13px !important;
}

.example-chip:hover {
    background: rgba(255,255,255,.18) !important;
}

/* =========================================================
   IMAGE UPLOAD
========================================================= */

#image-search-row {
    align-items: center !important;
    gap: 18px !important;
}

#image-upload {
    background: rgba(255,255,255,.08) !important;
    border: 1px dashed rgba(255,255,255,.45) !important;
    border-radius: 16px !important;
    color: #FFFFFF !important;
}

#image-search-button {
    background: var(--coral) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    min-height: 45px !important;
}

/* =========================================================
   FILTER PANEL
========================================================= */

#filter-panel {
    background: #1D1920 !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 17px clamp(18px, 3vw, 42px) 18px !important;
    gap: 10px !important;
}

#filter-panel h3 {
    color: #FFFFFF !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    margin: 0 !important;
}

#filter-row {
    align-items: center !important;
    gap: 17px !important;
}

#filter-row label,
#filter-row span {
    color: #D7CBD9 !important;
    font-size: 12px !important;
}

#gender-filter,
#category-filter,
#colour-filter,
#model-filter {
    background: transparent !important;
    border: none !important;
    min-width: 0 !important;
}

#gender-filter .wrap,
#model-filter .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 7px !important;
}

#gender-filter label,
#model-filter label {
    background: #211B24 !important;
    border: 1px solid #3D3342 !important;
    border-radius: 999px !important;
    padding: 6px 12px !important;
    cursor: pointer !important;
}

#gender-filter label:has(input:checked),
#model-filter label:has(input:checked) {
    background: #55306A !important;
    border-color: #80558F !important;
    color: #FFFFFF !important;
}

/* Category and colour dropdowns */

#category-filter input,
#colour-filter input {
    background: #211B24 !important;
    color: #FFFFFF !important;
    border: 1px solid #493D4D !important;
    border-radius: 999px !important;
}

/* Clear filters */

#clear-filters {
    background: transparent !important;
    color: #FF8A82 !important;
    border: 1px solid #6A3E46 !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    align-self: flex-end !important;
}

/* =========================================================
   RESULTS
========================================================= */

#results-panel {
    background: var(--dark) !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 24px clamp(18px, 3vw, 42px) 35px !important;
    gap: 13px !important;
}

#results-heading-row {
    align-items: center !important;
    justify-content: space-between !important;
}

#results-heading-row h3 {
    font-family: 'Instrument Serif', serif !important;
    font-size: 30px !important;
    font-weight: 400 !important;
    color: #FFFFFF !important;
    margin: 0 !important;
}

#results-heading-row p {
    color: #BDB2BF !important;
    font-size: 12px !important;
}

#parsed-chips {
    background: transparent !important;
    border: none !important;
}

#parsed-chips .textspan {
    border-radius: 999px !important;
    padding: 5px 12px !important;
    margin: 3px !important;
}

#result-note {
    background: #211B24 !important;
    border: 1px solid #302735 !important;
    border-radius: 12px !important;
    padding: 11px 15px !important;
    color: #D8CFDA !important;
    font-size: 13px !important;
}

/* =========================================================
   PRODUCT RESULT CARDS
========================================================= */

#product-results {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

#product-results .grid-wrap {
    gap: 17px !important;
}

#product-results .thumbnail-item {
    background: transparent !important;
    border: none !important;
    border-radius: 15px !important;
    overflow: hidden !important;
}

#product-results .thumbnail-item > img {
    background: #F6EEF2 !important;
    border-radius: 15px !important;
    aspect-ratio: 3 / 4 !important;
    object-fit: contain !important;
    padding: 9px !important;
    transition: transform .2s ease !important;
}

#product-results .thumbnail-item:hover > img {
    transform: scale(1.025);
}

#product-results .caption-label {
    color: #F0EAF1 !important;
    font-size: 12px !important;
    line-height: 1.6 !important;
    white-space: pre-line !important;
    text-align: left !important;
    padding: 7px 2px !important;
}

/* =========================================================
   RESPONSIVE
========================================================= */

@media (max-width: 900px) {
    #filter-row {
        flex-wrap: wrap !important;
    }

    #gender-filter,
    #category-filter,
    #colour-filter,
    #model-filter {
        flex: 1 1 45% !important;
    }

    #sample-gallery .grid-wrap {
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    }
}

@media (max-width: 600px) {
    #hero {
        padding: 18px 14px !important;
    }

    .hero-title {
        font-size: 35px !important;
    }

    #searchbar {
        border-radius: 18px !important;
        flex-wrap: wrap !important;
    }

    #search-button {
        width: 100% !important;
    }

    #filter-panel {
        padding: 14px !important;
    }

    #results-panel {
        padding: 18px 14px !important;
    }

    #results-heading-row h3 {
        font-size: 25px !important;
    }

    #sample-gallery .grid-wrap {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}
"""
