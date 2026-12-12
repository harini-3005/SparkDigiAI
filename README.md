# Spark Digi AI â€“ Multimodal AI Social Media Content & Brand Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Gemini](https://img.shields.io/badge/Google-Gemini_AI-purple)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Random_Forest-green)
![Database](https://img.shields.io/badge/Database-SQLite-blue)
![Analysis Coverage](https://img.shields.io/badge/Multimodal_Coverage-100%25-brightgreen)
![Validation](https://img.shields.io/badge/Validation-223%2F223-brightgreen)
![Status](https://img.shields.io/badge/Implementation-Completed-success)

## 1. Project Overview

Spark Digi AI is an intelligent multimodal social media content and brand intelligence platform that combines Generative AI, Natural Language Processing, Computer Vision, Machine Learning, and Data Analytics to help brands understand their historical social media performance and generate brand-aligned content.

The platform analyzes captions, hashtags, images, videos, engagement metrics, and historical publishing patterns to extract brand identity, identify inconsistent communication, predict engagement, and generate original social media campaign concepts.

The application supports three major social media platforms:

- Instagram
- Facebook
- LinkedIn

The system demonstrates its capabilities using EcoBloom, a synthetic sustainable lifestyle brand containing 100 historical social media posts.

---

## 2. Problem Statement

Brands frequently face challenges in maintaining consistent communication across multiple social media platforms, understanding audience preferences, identifying effective content formats, and producing original content.

Traditional social media analytics tools primarily focus on numerical engagement metrics and often lack integrated multimodal understanding and intelligent content generation.

Spark Digi AI addresses these challenges through a unified AI-powered platform that combines multimodal analysis, brand intelligence, content generation, originality detection, performance prediction, and campaign planning.

---

## 3. Key Features

### Multimodal Data Ingestion

- CSV dataset ingestion
- Historical social media post management
- Caption and hashtag processing
- Image and video integration
- Engagement metric calculation
- Dataset validation and cleaning
- Platform and content format filtering
- CSV export

### AI-Powered Text Analysis

- Sentiment analysis
- Tone identification
- Writing style analysis
- Keyword extraction
- Theme identification
- Audience relevance scoring
- Hashtag relevance scoring
- Call-to-action identification
- Promotional intensity analysis

### Computer Vision and Image Analysis

- Object recognition
- Visual theme identification
- Dominant color extraction
- Brand element recognition
- Image composition analysis
- Brightness and contrast analysis
- Visual quality assessment
- Design recommendations

### Video Intelligence

- Video metadata extraction
- Keyframe extraction
- Motion analysis
- Opening hook analysis
- Storytelling analysis
- Pacing assessment
- Brand element identification
- Engagement potential estimation
- Video improvement recommendations

### Brand Intelligence

- Automatic brand voice extraction
- Brand personality identification
- Core value extraction
- Content pillar identification
- Preferred vocabulary extraction
- Visual identity analysis
- Brand consistency scoring
- Inconsistent communication detection

### AI Content Studio

- Platform-specific caption generation
- Social media post generation
- Carousel content concepts
- Short video scripts
- Opening hooks
- Storyboard generation
- Hashtag suggestions
- Call-to-action generation
- Visual design recommendations
- AI-estimated brand alignment scoring

### Originality and Similarity Detection

- TF-IDF similarity analysis
- Cosine similarity calculation
- Gemini embedding-based semantic comparison
- Exact duplicate detection
- Historical content comparison
- Generated content comparison
- Originality scoring
- Similarity warnings

### Performance Analytics

- Historical engagement analysis
- Platform performance comparison
- Content format comparison
- Engagement prediction
- Random Forest regression
- Feature importance analysis
- Model evaluation
- Prediction history

### Intelligent Recommendations

- Topic-relevant hashtag recommendations
- Historical hashtag performance analysis
- Publishing day recommendations
- Publishing hour recommendations
- Content format recommendations
- Platform strategy recommendations

### AI Campaign Generator

- Generation of 10 brand-aligned campaign concepts
- Cross-platform campaign planning
- Campaign captions and hooks
- Visual concepts
- Short video scripts
- Storyboards
- Originality evaluation
- Engagement prediction
- Historical performance-based recommendations
- Campaign report export

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web dashboard |
| Google Gemini API | Generative AI and multimodal understanding |
| Gemini Embeddings | Semantic similarity analysis |
| OpenCV | Image and video processing |
| Pillow | Image manipulation |
| Scikit-learn | Machine learning and similarity analysis |
| Random Forest | Engagement prediction |
| TF-IDF | Text representation and lexical similarity |
| Pandas | Data processing and analysis |
| NumPy | Numerical computation |
| Plotly | Interactive data visualization |
| SQLite | Persistent data storage |
| Pydantic | Structured AI response validation |
| Pytest | Functional testing |
| Python-dotenv | Environment variable management |
| Git and GitHub | Version control |

---

## 5. System Architecture

```mermaid
flowchart TD
    A[Historical Social Media Dataset] --> B[Data Ingestion and Validation]

    B --> C[Text Analysis]
    B --> D[Image Analysis]
    B --> E[Video Analysis]
    B --> F[Engagement Analytics]

    C --> G[Multimodal Intelligence Engine]
    D --> G
    E --> G

    G --> H[Brand Voice Extraction]
    H --> I[Brand Consistency Analysis]

    H --> J[AI Content Generation]
    J --> K[Similarity and Originality Detection]

    F --> L[Random Forest Engagement Prediction]
    F --> M[Intelligent Recommendations]

    H --> N[AI Campaign Generator]
    K --> N
    L --> N
    M --> N

    G --> O[(SQLite Database)]
    I --> O
    J --> O
    L --> O
    N --> O

    O --> P[Streamlit Dashboard]
```

---

## 6. Dataset Description

The project uses a reproducible synthetic dataset representing EcoBloom, an environmentally conscious lifestyle brand.

EcoBloom promotes sustainability, zero-waste practices, environmentally friendly products, and mindful living.

### Dataset Statistics

| Attribute | Value |
|---|---:|
| Total historical posts | 100 |
| Brands | 1 |
| Supported platforms | 3 |
| Images | 100 |
| Videos | 23 |
| Image-format posts | 54 |
| Carousel-format posts | 23 |
| Video-format posts | 23 |
| Brand-aligned posts | 90 |
| Deliberately inconsistent posts | 10 |

### Platform Distribution

| Platform | Posts |
|---|---:|
| Instagram | 30 |
| Facebook | 24 |
| LinkedIn | 46 |
| Total | 100 |

### Dataset Attributes

- Post ID
- Brand name
- Social media platform
- Publishing date and time
- Content format
- Caption
- Hashtags
- Image path
- Video path
- Likes
- Comments
- Shares
- Saves
- Impressions
- Reach
- Engagement rate

### Engagement Rate Formula

```text
Engagement Rate (%) =
((Likes + Comments + Shares + Saves) / Reach) Ã— 100
```

The dataset includes synthetic engagement values and generated media assets. Carousel posts use a representative image rather than a complete multi-image carousel.

No unauthorized social media scraping is performed.

---

## 7. Historical Performance Statistics

| Metric | Value |
|---|---:|
| Total posts | 100 |
| Total likes | 30,976 |
| Total comments | 2,873 |
| Total shares | 3,011 |
| Total saves | 3,867 |
| Total interactions | 40,727 |
| Total reach | 786,434 |
| Total impressions | 1,034,866 |
| Average engagement rate | 5.16% |

These statistics describe the synthetic demonstration dataset.

---

## 8. Multimodal Analysis Results

The platform successfully processed all 100 historical social media posts.

| Analysis Type | Completed | Total | Coverage |
|---|---:|---:|---:|
| Text analysis | 100 | 100 | 100% |
| Image analysis | 100 | 100 | 100% |
| Video analysis | 23 | 23 | 100% |
| Overall | 223 | 223 | 100% |

### Batch Processing Results

| Metric | Result |
|---|---:|
| Requested posts | 100 |
| Processed posts | 100 |
| Fully analyzed posts | 100 |
| Partially analyzed posts | 0 |
| Failed posts | 0 |
| Pending posts | 0 |

### Structural Validation

| Metric | Result |
|---|---:|
| Total evaluated results | 223 |
| Passed | 223 |
| Failed | 0 |
| Validation pass rate | 100% |

All analysis results successfully passed structural validation.

Temporary Gemini API availability errors encountered during initial processing were resolved through cached retry processing without repeating successful analysis requests.

Structural validation confirms the completeness and validity of generated results. It does not independently establish semantic AI accuracy.

---

## 9. Extracted Brand Intelligence

### Brand Name

EcoBloom

### Brand Identity

An environmentally conscious lifestyle brand dedicated to promoting sustainability, zero-waste habits, and mindful everyday choices through educational, community-focused, and inspiring messaging.

### Brand Personality

- Inspirational
- Encouraging
- Conscious
- Community-oriented
- Mindful

### Primary Tone

Inspirational

### Secondary Tones

- Encouraging
- Welcoming
- Engaging

### Core Values

- Environmental sustainability
- Zero waste
- Conscious living
- Community building
- Ecological preservation

### Content Pillars

- Sustainability and conservation
- Zero-waste practices
- Eco-friendly living and products
- Community engagement

### Preferred Vocabulary

- Sustainable
- Green
- Conscious
- Earth-friendly
- Planet
- Zero waste
- Mindful choices
- Future generations

### Vocabulary to Avoid

- Buy now
- Sale
- Hurry up
- Cheap
- Throw away

### Extracted Visual Identity

| Color | Hex Code |
|---|---|
| Sage Green | `#A8D5BA` |
| Warm Cream | `#FFF8E7` |
| Beige | `#F5F5DC` |
| Pale Green | `#E8F5E9` |
| Soft Cream | `#FEF8E6` |

The refreshed brand profile incorporates all 100 text analyses, 100 image analyses, and 23 video analyses.

---

## 10. Brand Consistency Scoring

The brand consistency engine evaluates historical content using four weighted components.

| Component | Weight |
|---|---:|
| TF-IDF-based textual alignment | 40% |
| Vocabulary alignment | 20% |
| Tone alignment | 20% |
| Visual alignment | 20% |

### Classification Thresholds

| Consistency Score | Classification |
|---|---|
| 45â€“100 | Consistent |
| 25 to below 45 | Needs Improvement |
| Below 25 | Inconsistent |

The thresholds were calibrated using the synthetic demonstration dataset.

### Initial vs. Final Results

| Metric | Initial | Final |
|---|---:|---:|
| Historical posts | 100 | 100 |
| Consistent posts | 57 | 90 |
| Needs improvement | 33 | 0 |
| Inconsistent posts | 10 | 10 |
| Average consistency score | 44.07 | 54.01 |
| Average evidence coverage | 81% | 100% |

The final analysis was performed after refreshing the brand profile with complete multimodal evidence.

---

## 11. Brand Consistency Evaluation

| Evaluation Metric | Result |
|---|---:|
| Total evaluated posts | 100 |
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1 Score | 100% |
| ROC-AUC | 1.00 |

### Confusion Matrix

| Actual / Predicted | Consistent | Inconsistent |
|---|---:|---:|
| Consistent | 90 | 0 |
| Inconsistent | 0 | 10 |

All 10 deliberately inconsistent posts were correctly identified.

**Evaluation limitation:** These results represent performance on the synthetic calibration dataset used during threshold selection. They do not establish independent test accuracy or real-world generalization.

---

## 12. AI Content Generation

The AI Content Studio generates platform-specific content based on the extracted brand profile.

### Supported Content Types

- Social media posts
- Carousel content
- Short videos
- Product promotions
- Brand awareness content
- Educational content
- Campaign announcements

### Generated Content Includes

- Content title
- Platform-specific caption
- Opening hooks
- Relevant hashtags
- Call to action
- Target audience
- Visual concept
- Design guidelines
- Video script
- Scene-by-scene storyboard
- Recommended publishing time
- Recommended content format
- Brand alignment explanation
- AI-estimated brand alignment score

Generated content is stored in SQLite for future reference and similarity comparison.

Video generation produces scripts, concepts, and storyboard descriptions rather than rendered video files.

---

## 13. Similarity and Originality Detection

The originality engine compares generated content against historical posts and previously generated content.

### Techniques

- Text normalization
- TF-IDF vectorization
- Cosine similarity
- Exact duplicate detection
- Optional Gemini semantic embeddings
- Hybrid similarity scoring

### Similarity Classification

| Similarity Score | Classification |
|---|---|
| Exact normalized text match | Exact Duplicate |
| 85% and above | High Similarity |
| 65% to below 85% | Moderate Similarity |
| Below 65% | Low Similarity |

### Originality Formula

```text
Originality Score = (1 - Maximum Similarity) Ã— 100
```

### Functional Evaluation

| Test | Result |
|---|---|
| Exact duplicate detection | Passed |
| Case-insensitive duplicate detection | Passed |
| Punctuation normalization | Passed |
| Unrelated content detection | Passed |
| Original content comparison | Passed |
| Self-match exclusion | Passed |
| Semantic embedding integration | Passed |

**Total tests passed: 7/7**

Similarity and originality scores are heuristic estimates and do not guarantee absolute creative uniqueness.

---

## 14. Engagement Prediction

The platform uses a Random Forest Regressor to estimate potential engagement rates before publishing content.

### Input Features

- Social media platform
- Content format
- Caption length
- Word count
- Hashtag count
- Publishing hour
- Day of the week

Post-publication engagement metrics are excluded from prediction inputs.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| Number of estimators | 200 |
| Maximum depth | 8 |
| Minimum samples split | 4 |
| Minimum samples leaf | 2 |
| Random state | 42 |
| Dataset size | 100 |
| Training samples | 80 |
| Testing samples | 20 |
| Evaluation method | Chronological 80/20 split |

### Model Evaluation

| Metric | Random Forest |
|---|---:|
| Mean Absolute Error | 1.9391 |
| Root Mean Squared Error | 2.1635 |
| RÂ² Score | 0.2039 |

### Baseline Comparison

| Metric | Random Forest | Mean Baseline |
|---|---:|---:|
| MAE | 1.9391 | 1.8827 |
| RMSE | 2.1635 | 2.4249 |

The Random Forest model achieves lower RMSE than the mean baseline but slightly higher MAE.

The model demonstrates modest predictive capability. Its results are limited by the small synthetic dataset and should not be interpreted as guaranteed real-world engagement outcomes.

### Functional Evaluation

- Total tests: 12
- Passed: 12
- Failed: 0
- Functional test pass rate: 100%

---

## 15. Intelligent Recommendations

The recommendation engine analyzes historical engagement patterns to provide hashtag, publishing schedule, content format, and platform recommendations.

### Hashtag Recommendation Weights

| Component | Weight |
|---|---:|
| Topic relevance | 45% |
| Historical engagement performance | 35% |
| Usage frequency | 20% |

### Example Recommended Hashtags

```text
#ecobloom
#savetheplanet
#consciousliving
#zerowaste
#ecoproducts
#gogreen
#ecofriendly
#greenlifestyle
#sustainableliving
#earthfriendly
```

### Instagram Content Format Performance

| Format | Average Engagement | Historical Posts |
|---|---:|---:|
| Video | 7.31% | 7 |
| Carousel | 4.84% | 8 |
| Image | 4.56% | 15 |

### Historical Platform Performance

| Platform | Average Engagement |
|---|---:|
| Facebook | 5.75% |
| Instagram | 5.27% |
| LinkedIn | 4.78% |

### Example Publishing Recommendation

- Platform: Instagram
- Best observed time slot: Friday, 15:00
- Average historical engagement: 7.33%
- Supporting historical posts: 2

Publishing recommendations are based on observed synthetic historical performance. Small sample sizes and unspecified dataset time zones limit their reliability.

---

## 16. AI Campaign Generator

The advanced campaign generation module analyzes 100 historical posts and generates 10 brand-aligned social media campaign concepts.

Each campaign includes:

- Campaign name and concept
- Target platform
- Content format
- Marketing objective
- Target audience
- Content pillar
- Caption
- Hooks and hashtags
- Call to action
- Visual design concept
- Video script and storyboard, where applicable
- Brand alignment estimate
- Originality evaluation
- Predicted engagement
- Publishing recommendation
- Success metrics

### Generated Campaign Concepts

| ID | Campaign Name | Platform | Format |
|---|---|---|---|
| CAMP_001 | The Morning Ritual Shift | Instagram | Video |
| CAMP_002 | Roots of Resilience | Facebook | Carousel |
| CAMP_003 | Mindful Workspace Blueprint | LinkedIn | Image |
| CAMP_004 | The Zero-Waste Pantry Path | Instagram | Video |
| CAMP_005 | Echoes of the Earth | Facebook | Carousel |
| CAMP_006 | Conscious Wardrobe Care | Instagram | Video |
| CAMP_007 | The Green Habit Circle | LinkedIn | Image |
| CAMP_008 | Botanical Bath & Body Refinement | Facebook | Video |
| CAMP_009 | The Hydration Horizon | Instagram | Carousel |
| CAMP_010 | Conscious Packaging Reflections | LinkedIn | Image |

### Campaign Performance Summary

| Metric | Result |
|---|---:|
| Historical posts analyzed | 100 |
| Campaigns generated | 10 |
| Instagram campaigns | 4 |
| Facebook campaigns | 3 |
| LinkedIn campaigns | 3 |
| Video concepts | 4 |
| Carousel concepts | 3 |
| Image concepts | 3 |
| Average AI-estimated brand alignment | 96.30% |
| Average lexical originality score | 80.91% |
| Average predicted engagement | 5.97% |
| Successful engagement predictions | 10 |
| Campaigns requiring similarity review | 0 |

### Campaign Evaluation

| Metric | Result |
|---|---:|
| Functional tests | 22 |
| Passed | 22 |
| Failed | 0 |
| Test pass rate | 100% |

The saved campaign collection was generated using the initial brand profile before the final multimodal profile refresh.

Brand alignment scores are LLM estimates, originality scores are lexical similarity-based estimates, and engagement predictions are model estimates rather than observed campaign outcomes.

---

## 17. Dashboard Modules

| Module | Description |
|---|---|
| Overview | Historical performance and dataset overview |
| Data Ingestion | Dataset loading, validation, filtering and export |
| Multimodal Analysis | Text, image and video intelligence |
| Brand Intelligence | Brand voice, visual identity and consistency evaluation |
| AI Content Studio | Content generation and originality analysis |
| Performance Analytics | Engagement prediction and recommendations |
| Campaign Generator | Campaign planning, evaluation and export |

---

## 18. Dashboard Screenshots

### 18.1 Overview Dashboard

![Overview Dashboard](assets/screenshots/01_overview.png)

### 18.2 Data Ingestion

![Data Ingestion](assets/screenshots/02_data_ingestion.png)

### 18.3 Multimodal Analysis

![Multimodal Analysis](assets/screenshots/03_multimodal_analysis.png)

### 18.4 Brand Intelligence

![Brand Intelligence](assets/screenshots/04_brand_intelligence.png)

### 18.5 AI Content Studio

![AI Content Studio](assets/screenshots/05_content_studio.png)

### 18.6 Performance Analytics

![Performance Analytics](assets/screenshots/06_performance_analytics.png)

### 18.7 Campaign Generator

![Campaign Generator](assets/screenshots/07_campaign_generator.png)

---

## 19. Database Architecture

SQLite is used for persistent storage.

| Table | Purpose |
|---|---|
| posts | Historical social media posts |
| analysis_results | Cached multimodal and consistency results |
| brand_profiles | Extracted brand intelligence profiles |
| generated_content | AI-generated social media content |
| performance_predictions | Engagement prediction history |
| campaigns | Generated campaign collections |

### Database Relationship

```mermaid
erDiagram
    POSTS ||--o{ ANALYSIS_RESULTS : contains

    POSTS {
        string post_id PK
        string brand_name
        string platform
        string caption
        float engagement_rate
    }

    ANALYSIS_RESULTS {
        int id PK
        string post_id FK
        string analysis_type
        string result_json
    }

    BRAND_PROFILES {
        int id PK
        string brand_name
        string profile_json
    }

    GENERATED_CONTENT {
        int id PK
        string brand_name
        string platform
        string content_json
        float similarity_score
    }

    PERFORMANCE_PREDICTIONS {
        int id PK
        string platform
        string content_format
        float predicted_engagement
    }

    CAMPAIGNS {
        int id PK
        string brand_name
        string campaign_name
        string campaign_json
    }
```

Brand names provide logical associations across brand-related tables.

---

## 20. Project Structure

```text
SparkDigiAI/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ config.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â”‚
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml
â”‚
â”œâ”€â”€ modules/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ ingestion.py
â”‚   â”œâ”€â”€ text_analysis.py
â”‚   â”œâ”€â”€ image_analysis.py
â”‚   â”œâ”€â”€ video_analysis.py
â”‚   â”œâ”€â”€ multimodal_analysis.py
â”‚   â”œâ”€â”€ brand_voice.py
â”‚   â”œâ”€â”€ brand_consistency.py
â”‚   â”œâ”€â”€ content_generator.py
â”‚   â”œâ”€â”€ similarity.py
â”‚   â”œâ”€â”€ performance.py
â”‚   â”œâ”€â”€ recommendations.py
â”‚   â””â”€â”€ campaign_generator.py
â”‚
â”œâ”€â”€ utils/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ gemini_client.py
â”‚   â”œâ”€â”€ database.py
â”‚   â””â”€â”€ helpers.py
â”‚
â”œâ”€â”€ pages/
â”‚   â”œâ”€â”€ 1_Data_Ingestion.py
â”‚   â”œâ”€â”€ 2_Multimodal_Analysis.py
â”‚   â”œâ”€â”€ 3_Brand_Intelligence.py
â”‚   â”œâ”€â”€ 4_AI_Content_Studio.py
â”‚   â”œâ”€â”€ 5_Performance_Analytics.py
â”‚   â””â”€â”€ 6_Campaign_Generator.py
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ historical_posts.csv
â”‚   â”œâ”€â”€ evaluation_labels.csv
â”‚   â”œâ”€â”€ generate_dataset.py
â”‚   â”œâ”€â”€ generate_media.py
â”‚   â”œâ”€â”€ images/
â”‚   â”œâ”€â”€ videos/
â”‚   â””â”€â”€ processed/
â”‚
â”œâ”€â”€ assets/
â”‚   â””â”€â”€ screenshots/
â”‚       â”œâ”€â”€ 01_overview.png
â”‚       â”œâ”€â”€ 02_data_ingestion.png
â”‚       â”œâ”€â”€ 03_multimodal_analysis.png
â”‚       â”œâ”€â”€ 04_brand_intelligence.png
â”‚       â”œâ”€â”€ 05_content_studio.png
â”‚       â”œâ”€â”€ 06_performance_analytics.png
â”‚       â””â”€â”€ 07_campaign_generator.png
â”‚
â”œâ”€â”€ outputs/
â”‚   â””â”€â”€ campaigns/
â”‚
â”œâ”€â”€ tests/
â”‚   â”œâ”€â”€ test_gemini.py
â”‚   â”œâ”€â”€ test_modules.py
â”‚   â”œâ”€â”€ evaluate_multimodal.py
â”‚   â”œâ”€â”€ evaluate_brand_consistency.py
â”‚   â”œâ”€â”€ evaluate_similarity.py
â”‚   â”œâ”€â”€ evaluate_performance.py
â”‚   â”œâ”€â”€ evaluate_recommendations.py
â”‚   â””â”€â”€ evaluate_campaigns.py
â”‚
â””â”€â”€ docs/
    â””â”€â”€ technical_documentation.md
```

---

## 21. Installation and Setup

### Prerequisites

- Python
- Git
- Google Gemini API key
- Internet connection for AI generation

The project was developed using Python 3.14.3. Compatibility with other Python versions depends on the installed dependencies.

### Step 1: Clone the Repository

```bash
git clone https://github.com/harini-3005/SparkDigiAI.git
cd SparkDigiAI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

A Gemini API key can be obtained from:

https://aistudio.google.com/apikey

Model availability and API quotas depend on the user's Google account and current Gemini API configuration.

Never commit the actual `.env` file or API key to GitHub.

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 22. Application Usage

1. Launch the Streamlit application.
2. Open the Data Ingestion page.
3. Load the EcoBloom demonstration dataset.
4. Navigate to Multimodal Analysis.
5. Analyze individual posts or perform batch analysis.
6. Extract the brand voice profile.
7. Calculate brand consistency scores.
8. Generate content using AI Content Studio.
9. Evaluate content similarity and originality.
10. Train the engagement prediction model.
11. Explore intelligent publishing recommendations.
12. Generate 10 campaign concepts.
13. Export analysis and campaign reports.

Previously saved analysis results can be reused through SQLite caching.

---

## 23. Command-Line Execution

### Generate the Synthetic Dataset

```bash
python data/generate_dataset.py
```

### Generate Image and Video Assets

```bash
python data/generate_media.py
```

### Ingest Historical Posts

```bash
python -c "from modules.ingestion import ingest_dataset; ingest_dataset()"
```

### Run Complete Multimodal Analysis

```bash
python -m modules.multimodal_analysis --all --delay 5
```

### Extract Brand Voice

```bash
python -m modules.brand_voice
```

### Refresh Brand Voice

```bash
python -c "from modules.brand_voice import extract_brand_voice; extract_brand_voice('EcoBloom', force=True)"
```

### Run Brand Consistency Analysis

```bash
python -m modules.brand_consistency
```

### Generate AI Content

```bash
python -m modules.content_generator
```

### Run Similarity Analysis

```bash
python -m modules.similarity
```

### Train Engagement Prediction Model

```bash
python -m modules.performance
```

### Generate Recommendations

```bash
python -m modules.recommendations
```

### Generate Campaign Concepts

```bash
python -m modules.campaign_generator
```

Some commands require the historical dataset to be ingested and relevant brand profiles or analysis results to be available.

AI-generated results may vary between executions.

---

## 24. Testing and Evaluation

### Core Functional Tests

```bash
python -m pytest tests/test_modules.py -v
```

### Multimodal Evaluation

```bash
python -m tests.evaluate_multimodal
```

### Brand Consistency Evaluation

```bash
python -m tests.evaluate_brand_consistency
```

### Similarity Evaluation

```bash
python -m tests.evaluate_similarity
```

### Performance Model Evaluation

```bash
python -m tests.evaluate_performance
```

### Recommendation Evaluation

```bash
python -m tests.evaluate_recommendations
```

### Campaign Evaluation

```bash
python -m tests.evaluate_campaigns
```

### Compilation Check

```bash
python -m compileall -q app.py config.py modules utils pages tests
```

---

## 25. Final Testing Summary

### Functional Tests

| Test Module | Total | Passed | Failed |
|---|---:|---:|---:|
| Core modules | 10 | 10 | 0 |
| Similarity engine | 7 | 7 | 0 |
| Performance prediction | 12 | 12 | 0 |
| Campaign generator | 22 | 22 | 0 |
| Total | 51 | 51 | 0 |

### Multimodal Structural Validation

| Metric | Result |
|---|---:|
| Analysis results evaluated | 223 |
| Passed | 223 |
| Failed | 0 |
| Validation pass rate | 100% |

### Brand Classification Evaluation

| Metric | Result |
|---|---:|
| Historical posts evaluated | 100 |
| Correct classifications | 100 |
| Incorrect classifications | 0 |
| Calibration dataset accuracy | 100% |

Functional test success, structural validation, and classification evaluation are separate measures and should not be interpreted as overall real-world AI accuracy.

---

## 26. Generated Reports

The platform produces structured JSON and CSV reports for analysis, evaluation, and campaign planning.

```text
data/processed/
â”œâ”€â”€ multimodal_results.json
â”œâ”€â”€ multimodal_evaluation.json
â”œâ”€â”€ brand_consistency_report.json
â”œâ”€â”€ brand_consistency_evaluation.json
â”œâ”€â”€ consistency_predictions.csv
â”œâ”€â”€ similarity_evaluation.json
â”œâ”€â”€ performance_evaluation.json
â”œâ”€â”€ performance_predictions.csv
â”œâ”€â”€ performance_test_report.json
â”œâ”€â”€ performance_model.pkl
â”œâ”€â”€ hashtag_recommendations.json
â”œâ”€â”€ intelligent_recommendations.json
â””â”€â”€ campaign_evaluation.json
```

Campaign collection reports are exported to:

```text
outputs/campaigns/
```

Reports can be regenerated using the corresponding module and evaluation commands.

---

## 27. Security and Responsible AI

The project incorporates the following security and responsible AI practices:

- API keys managed through environment variables.
- Sensitive credentials excluded from version control.
- Structured AI response validation using Pydantic.
- Parameterized SQLite database operations.
- Local media path validation.
- Video file size restrictions.
- Cached analysis results to reduce unnecessary API requests.
- API availability and quota error handling.
- No unauthorized social media scraping.
- Clear identification of synthetic data.
- Transparent disclosure of AI-generated estimates.
- Human review recommended before publishing generated content.

Serialized machine learning model files should only be loaded from trusted sources.

---

## 28. Limitations

- The demonstration dataset is synthetic.
- Real-world brand datasets have not been independently evaluated.
- Brand consistency thresholds were calibrated on the demonstration dataset.
- The engagement prediction model uses a relatively small dataset.
- The Random Forest model does not outperform the mean baseline on every evaluation metric.
- AI-generated brand alignment scores are subjective estimates.
- Structural validation does not establish semantic accuracy.
- Lexical similarity cannot detect every form of conceptual duplication.
- Semantic similarity is evaluated over shortlisted reference content.
- Campaign originality checks do not cover every previous campaign collection.
- Generated video outputs are scripts and storyboards rather than rendered videos.
- Publishing recommendations depend on historical sample sizes.
- AI functionality requires internet access and Gemini API availability.
- Live social media publishing and scheduling integrations are not implemented.

---

## 29. Future Enhancements

- Official social media API integration
- Real-time social media analytics
- Automated content scheduling
- Competitor brand intelligence
- Multilingual content generation
- Independent real-world dataset evaluation
- Advanced engagement forecasting
- Audience segmentation
- AI-generated visual assets
- Automated video generation
- Advanced semantic originality detection
- Cross-campaign similarity comparison
- Multi-user authentication
- Cloud deployment
- Scalable background processing
- Human approval workflows

---

## 30. Technical Documentation

Detailed system architecture, methodology, implementation details, database design, evaluation results, and limitations are available in:

[Technical Documentation](docs/technical_documentation.md)

---

## 31. Project Deliverables

- Multimodal social media analysis engine
- Historical dataset containing 100 posts
- Image and video intelligence modules
- Brand voice extraction engine
- Brand consistency evaluation system
- AI-powered content generation platform
- Similarity and originality detection engine
- Engagement prediction model
- Intelligent recommendation engine
- Interactive performance analytics dashboard
- Ten brand-aligned campaign concepts
- Campaign scripts and storyboards
- Functional test and evaluation reports
- Technical documentation
- Seven dashboard screenshots

---

## 32. Final Project Results

| Achievement | Result |
|---|---:|
| Historical posts processed | 100/100 |
| Text analysis coverage | 100% |
| Image analysis coverage | 100% |
| Video analysis coverage | 100% |
| Multimodal structural validation | 223/223 |
| Brand evidence coverage | 100% |
| Inconsistent posts detected | 10/10 |
| Calibration dataset classification accuracy | 100% |
| Functional tests passed | 51/51 |
| Campaign concepts generated | 10/10 |
| Dashboard modules implemented | 7 |
| Dashboard screenshots | 7 |

---

## 33. Conclusion

Spark Digi AI demonstrates how Generative AI, Natural Language Processing, Computer Vision, Machine Learning, and Data Analytics can be integrated into a unified social media intelligence platform.

The system successfully analyzes 100 historical social media posts, completes 223 multimodal analysis operations, extracts a comprehensive brand profile, identifies inconsistent communication, generates platform-specific content, estimates engagement, and produces ten brand-aligned campaign concepts.

The project provides an end-to-end demonstration of intelligent, data-driven social media content creation and brand management while transparently documenting its evaluation methodology and limitations.

---

## 34. Developer

**Harini V S**

Artificial Intelligence and Data Science

GitHub: [harini-3005](https://github.com/harini-3005)

Developed as part of the Spark Digi AI technical assessment.

---

**Spark Digi AI â€“ Transforming Social Media Data into Intelligent Brand Strategies.**
