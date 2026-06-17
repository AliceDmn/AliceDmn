import re
from io import BytesIO

import altair as alt
import pandas as pd
import streamlit as st


DASHBOARD_TITLE = "Firm Pulse Survey - May 2026"
COHORT_OF_INTEREST = "Tech Ecosystem colleagues"

NONE_OPTION = "None / not available"
AGREE_WORDS = ("agree", "strongly agree")
SENTIMENT_WORDS = ("good", "great")

STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "always",
    "because",
    "been",
    "being",
    "better",
    "could",
    "from",
    "have",
    "having",
    "just",
    "more",
    "much",
    "need",
    "needs",
    "only",
    "other",
    "people",
    "really",
    "should",
    "still",
    "than",
    "that",
    "their",
    "there",
    "they",
    "this",
    "those",
    "through",
    "very",
    "want",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "work",
    "working",
    "would",
    "your",
}


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize(value) -> str:
    return re.sub(r"\s+", " ", clean_text(value).lower())


def readable_column_name(column) -> str:
    return str(column).strip()


def contains_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def load_excel(uploaded_file) -> dict[str, pd.DataFrame]:
    return pd.read_excel(uploaded_file, sheet_name=None)


def column_options(df: pd.DataFrame) -> list[str]:
    return [NONE_OPTION, *[readable_column_name(column) for column in df.columns]]


def find_column_by_name(df: pd.DataFrame, keywords: tuple[str, ...]) -> str | None:
    for column in df.columns:
        name = normalize(column)
        if any(keyword in name for keyword in keywords):
            return readable_column_name(column)
    return None


def detect_cohort_column(df: pd.DataFrame) -> str | None:
    cohort_value = COHORT_OF_INTEREST.lower()
    for column in df.columns:
        values = df[column].dropna().astype(str).str.lower()
        if values.str.contains(cohort_value, regex=False).any():
            return readable_column_name(column)

    return find_column_by_name(
        df,
        (
            "cohort",
            "population",
            "audience",
            "group",
            "team",
            "department",
            "division",
            "function",
            "business",
            "ecosystem",
        ),
    )


def detect_agreement_column(df: pd.DataFrame) -> str | None:
    best_column = None
    best_score = 0

    for column in df.columns:
        name = normalize(column)
        values = df[column].dropna().map(normalize)
        if values.empty:
            continue

        agree_like = values.map(is_agreement_response).mean()
        score = agree_like
        if "agree" in name or "agreement" in name:
            score += 0.5
        if "monthly" in name or "question" in name:
            score += 0.25
        if "sentiment" in name:
            score -= 0.5

        if score > best_score:
            best_score = score
            best_column = readable_column_name(column)

    return best_column if best_score > 0 else None


def detect_sentiment_column(df: pd.DataFrame) -> str | None:
    best_column = None
    best_score = 0

    for column in df.columns:
        name = normalize(column)
        values = df[column].dropna().map(normalize)
        if values.empty:
            continue

        sentiment_like = values.map(is_good_or_great_response).mean()
        score = sentiment_like
        if "sentiment" in name or "mood" in name or "feeling" in name:
            score += 0.5
        if "agree" in name or "agreement" in name:
            score -= 0.5

        if score > best_score:
            best_score = score
            best_column = readable_column_name(column)

    return best_column if best_score > 0 else None


def detect_free_text_column(df: pd.DataFrame, excluded_columns: set[str]) -> str | None:
    best_column = None
    best_score = 0

    for column in df.columns:
        column_name = readable_column_name(column)
        if column_name in excluded_columns:
            continue

        values = df[column].dropna().map(clean_text)
        if values.empty:
            continue

        name = normalize(column)
        average_length = values.str.len().mean()
        long_response_share = (values.str.len() >= 25).mean()

        score = long_response_share + min(average_length / 150, 1)
        if any(
            keyword in name
            for keyword in (
                "comment",
                "free text",
                "feedback",
                "open",
                "verbatim",
                "theme",
                "tell us",
                "explain",
                "why",
            )
        ):
            score += 1

        if score > best_score:
            best_score = score
            best_column = column_name

    return best_column if best_score > 0 else None


def is_agreement_response(value: str) -> bool:
    text = normalize(value)
    if not text:
        return False

    if "disagree" in text:
        return False
    if "agree" in text:
        return True
    if text in {"yes", "y", "true"}:
        return True
    return False


def is_good_or_great_response(value: str) -> bool:
    text = normalize(value)
    if not text:
        return False
    return text in SENTIMENT_WORDS or contains_any(text, SENTIMENT_WORDS)


def calculate_percentage(series: pd.Series, positive_check) -> tuple[int, int, float | None]:
    answered = series.dropna().map(clean_text)
    answered = answered[answered != ""]
    denominator = len(answered)
    if denominator == 0:
        return 0, 0, None

    numerator = int(answered.map(positive_check).sum())
    return numerator, denominator, numerator / denominator


def make_metric_card(title: str, value: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_percentage(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.0%}"


def tokenize_comments(comments: pd.Series) -> list[str]:
    words: list[str] = []
    for comment in comments.dropna().map(normalize):
        words.extend(re.findall(r"[a-z][a-z']{2,}", comment))
    return [word for word in words if word not in STOPWORDS]


def top_themes(comments: pd.Series, limit: int = 12) -> pd.DataFrame:
    words = tokenize_comments(comments)
    if not words:
        return pd.DataFrame(columns=["theme", "mentions"])

    counts = pd.Series(words).value_counts().head(limit)
    return counts.rename_axis("theme").reset_index(name="mentions")


def convert_comments_to_csv(df: pd.DataFrame, text_column: str) -> bytes:
    comments = df[[text_column]].copy()
    comments = comments.rename(columns={text_column: "raw_free_text"})
    comments = comments[comments["raw_free_text"].map(clean_text) != ""]
    return comments.to_csv(index=False).encode("utf-8")


def apply_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                max-width: 1050px;
                padding-top: 2rem;
            }
            .subtitle {
                color: #555;
                font-size: 1.1rem;
                margin-bottom: 1.25rem;
            }
            .metric-card {
                background: #f7f4ff;
                border: 1px solid #ded5ff;
                border-radius: 18px;
                padding: 1.25rem;
                min-height: 170px;
            }
            .metric-title {
                color: #4d3b78;
                font-size: 1rem;
                font-weight: 700;
                margin-bottom: 0.8rem;
            }
            .metric-value {
                color: #241044;
                font-size: 3.2rem;
                font-weight: 800;
                line-height: 1;
            }
            .metric-detail {
                color: #5f5870;
                font-size: 0.95rem;
                margin-top: 0.8rem;
            }
            .notice {
                background: #fff7e6;
                border: 1px solid #ffd591;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                color: #5c3b00;
            }
            .theme-chip {
                display: inline-block;
                background: #efe7ff;
                color: #31135f;
                border-radius: 999px;
                padding: 0.45rem 0.75rem;
                margin: 0.25rem;
                font-weight: 650;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title=DASHBOARD_TITLE, page_icon="📊", layout="wide")
    apply_styles()

    st.title(DASHBOARD_TITLE)
    st.markdown(
        f'<div class="subtitle">Cohort of interest: <strong>{COHORT_OF_INTEREST}</strong></div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload the Excel survey file",
        type=["xlsx", "xls"],
        help="The dashboard reads the uploaded file in your browser session.",
    )

    if uploaded_file is None:
        st.info(
            "Upload the Excel file to see the two pulse metrics, key themes, and the purple-data download."
        )
        st.stop()

    workbook = load_excel(uploaded_file)
    sheet_name = st.sidebar.selectbox("Sheet", list(workbook.keys()))
    raw_df = workbook[sheet_name].dropna(how="all")

    if raw_df.empty:
        st.warning("This sheet is empty. Please choose another sheet.")
        st.stop()

    raw_df.columns = [readable_column_name(column) for column in raw_df.columns]

    detected_cohort = detect_cohort_column(raw_df)
    detected_agreement = detect_agreement_column(raw_df)
    detected_sentiment = detect_sentiment_column(raw_df)
    detected_text = detect_free_text_column(
        raw_df,
        {
            column
            for column in (detected_cohort, detected_agreement, detected_sentiment)
            if column
        },
    )

    options = column_options(raw_df)

    with st.sidebar.expander("Data mapping", expanded=False):
        cohort_column = st.selectbox(
            "Cohort column",
            options,
            index=options.index(detected_cohort) if detected_cohort in options else 0,
        )
        cohort_filter = st.text_input("Cohort value", COHORT_OF_INTEREST)
        agreement_column = st.selectbox(
            "Monthly question agreement column",
            options,
            index=options.index(detected_agreement) if detected_agreement in options else 0,
        )
        sentiment_column = st.selectbox(
            "Sentiment column",
            options,
            index=options.index(detected_sentiment) if detected_sentiment in options else 0,
        )
        text_column = st.selectbox(
            "Free text column",
            options,
            index=options.index(detected_text) if detected_text in options else 0,
        )

    df = raw_df.copy()
    if cohort_column != NONE_OPTION:
        cohort_mask = df[cohort_column].map(normalize).str.contains(
            normalize(cohort_filter), regex=False, na=False
        )
        df = df[cohort_mask]

    st.caption(f"Showing {len(df):,} responses from {sheet_name}.")

    if df.empty:
        st.warning(
            f"No responses matched the cohort value '{cohort_filter}'. Check the cohort column or value in the sidebar."
        )
        st.stop()

    if agreement_column == NONE_OPTION or sentiment_column == NONE_OPTION:
        st.warning("Choose the agreement and sentiment columns in the sidebar to calculate the KPIs.")
    else:
        agree_yes, agree_total, agree_pct = calculate_percentage(
            df[agreement_column], is_agreement_response
        )
        sentiment_yes, sentiment_total, sentiment_pct = calculate_percentage(
            df[sentiment_column], is_good_or_great_response
        )

        left, right = st.columns(2)
        with left:
            make_metric_card(
                "% agreeing to the monthly question",
                format_percentage(agree_pct),
                f"{agree_yes:,} of {agree_total:,} responses",
            )
        with right:
            make_metric_card(
                "% reporting good or great sentiment",
                format_percentage(sentiment_pct),
                f"{sentiment_yes:,} of {sentiment_total:,} responses",
            )

    st.divider()
    st.subheader("Key themes from free text")

    if text_column == NONE_OPTION:
        st.warning("Choose the free text column in the sidebar to show themes and enable download.")
        st.stop()

    comments = df[text_column].dropna().map(clean_text)
    comments = comments[comments != ""]

    if comments.empty:
        st.info("No free text comments are available for this cohort.")
    else:
        themes = top_themes(comments)
        if themes.empty:
            st.info("There are comments, but no repeated themes were detected.")
        else:
            chips = "".join(
                f'<span class="theme-chip">{row.theme} · {row.mentions}</span>'
                for row in themes.itertuples(index=False)
            )
            st.markdown(chips, unsafe_allow_html=True)

            chart = (
                alt.Chart(themes)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("mentions:Q", title="Mentions"),
                    y=alt.Y("theme:N", title=None, sort="-x"),
                    color=alt.value("#6f42c1"),
                    tooltip=["theme", "mentions"],
                )
                .properties(height=320)
            )
            st.altair_chart(chart, use_container_width=True)

    st.divider()
    st.subheader("Purple data")
    st.markdown(
        '<div class="notice"><strong>Please do not share.</strong> This download contains raw free text responses.</div>',
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download raw free text - purple data, please do not share",
        data=convert_comments_to_csv(df, text_column),
        file_name="purple_data_please_do_not_share.csv",
        mime="text/csv",
        disabled=comments.empty,
    )


if __name__ == "__main__":
    main()
