# TECHNICAL DOCUMENTATION

# Spark Digi AI
## Multimodal AI Social Media Content & Brand Intelligence Platform

---

**Developed by:** Harini V S

**Department:** Artificial Intelligence and Data Science

**Project Type:** Technical Assessment

**Organization:** Spark Digi AI

**Version:** 1.0

**Development Environment:** Python 3.14.3, Visual Studio Code

**Project Status:** Implementation and Evaluation Completed

---

## Table of Contents

1. Abstract
2. Introduction
3. Problem Statement
4. Project Objectives
5. Project Scope
6. Functional Requirements
7. Non-Functional Requirements
8. Technology Stack
9. System Architecture
10. System Workflow
11. Dataset Description
12. Data Ingestion and Preprocessing
13. Multimodal Analysis Engine
14. Brand Voice Extraction
15. Brand Consistency Analysis
16. AI Content Generation
17. Similarity and Originality Detection
18. Engagement Prediction Model
19. Intelligent Recommendation Engine
20. Advanced Campaign Generation
21. Database Architecture
22. User Interface Design
23. Project Directory Structure
24. Installation and Configuration
25. Testing Methodology
26. Final Evaluation Results
27. Error Handling and Recovery
28. Security and Responsible AI
29. System Limitations
30. Future Enhancements
31. Requirement and Deliverable Mapping
32. Conclusion
33. References
34. Developer Information

---

## 1. Abstract

The rapid growth of social media platforms has created a significant need for intelligent systems capable of understanding brand communication, analyzing multimedia content, predicting audience engagement, and generating original marketing content.

Spark Digi AI is a multimodal artificial intelligence platform that integrates Generative AI, Natural Language Processing, Computer Vision, Machine Learning, and Data Analytics into a unified social media intelligence system.

The platform analyzes historical social media posts containing captions, hashtags, images, videos, and engagement metrics. Google Gemini is utilized for multimodal understanding, brand voice extraction, and structured content generation. OpenCV and Pillow are used for visual processing, while Scikit-learn supports similarity analysis and engagement prediction.

The system demonstrates its capabilities using EcoBloom, a synthetic sustainable lifestyle brand consisting of 100 historical social media posts, 100 images, and 23 videos.

The completed system achieved 100% multimodal analysis coverage, successfully validating all 223 analysis results. The brand consistency engine identified all 10 deliberately inconsistent posts within the synthetic calibration dataset.

Additionally, the platform generated 10 brand-aligned campaign concepts across Instagram, Facebook, and LinkedIn, including captions, hooks, hashtags, visual concepts, video scripts, storyboards, originality estimates, and predicted engagement.

An interactive Streamlit dashboard provides access to all major functionalities.

**Keywords:** Generative AI, Multimodal AI, NLP, Computer Vision, Brand Intelligence, Social Media Analytics, Random Forest, Content Generation, Gemini API.

---

## 2. Introduction

Social media has become an essential communication channel for businesses and organizations. Brands regularly publish text, images, videos, and promotional campaigns across multiple platforms to engage their audiences.

However, maintaining consistent brand identity while continuously producing original and relevant content is challenging.

Traditional analytics systems primarily provide quantitative information such as likes, comments, impressions, and reach. These systems often lack the ability to understand the semantic meaning, visual identity, tone, and contextual relevance of social media content.

Spark Digi AI addresses this limitation by integrating multimodal artificial intelligence with historical performance analytics.

The proposed platform enables brands to:

- Understand historical content.
- Extract brand personality and communication patterns.
- Identify inconsistent messaging.
- Generate platform-specific content.
- Detect duplicate or highly similar content.
- Estimate future engagement.
- Recommend hashtags and publishing strategies.
- Generate complete social media campaign concepts.

---

## 3. Problem Statement

Organizations managing multiple social media platforms encounter several challenges:

1. Inconsistent brand communication across different platforms.
2. Difficulty understanding large volumes of multimedia content.
3. Limited knowledge of audience preferences.
4. Repetitive or duplicate content generation.
5. Lack of intelligent engagement prediction.
6. Inefficient hashtag and publishing strategies.
7. Time-consuming manual campaign planning.
8. Limited integration between analytics and generative AI tools.

A unified intelligent system is required to analyze historical social media content, extract brand identity, evaluate consistency, generate original content, and provide data-driven recommendations.

Spark Digi AI provides an integrated solution to these challenges through multimodal AI and machine learning.

---

## 4. Project Objectives

### 4.1 Primary Objective

To develop an intelligent multimodal social media content and brand intelligence platform capable of analyzing historical content and generating data-driven, brand-aligned marketing strategies.

### 4.2 Secondary Objectives

- Ingest structured historical social media datasets.
- Analyze captions and hashtags using NLP and Generative AI.
- Extract visual characteristics from images and videos.
- Identify brand personality, tone, vocabulary, and core values.
- Evaluate brand consistency across historical posts.
- Generate content for Instagram, Facebook, and LinkedIn.
- Generate short video scripts, hooks, and storyboards.
- Detect duplicate and highly similar content.
- Predict engagement using machine learning.
- Recommend hashtags, publishing schedules, and content formats.
- Generate ten distinct brand-aligned campaign concepts.
- Provide interactive analytics dashboards.
- Store analysis results and generated content.
- Export structured reports for further evaluation.

---

## 5. Project Scope

### 5.1 Included Functionalities

The project includes:

- Historical CSV dataset ingestion.
- Text, image, and video analysis.
- Multimodal AI processing.
- Brand voice extraction.
- Brand consistency scoring.
- AI-powered social media content generation.
- Lexical and semantic similarity analysis.
- Engagement prediction.
- Hashtag intelligence.
- Publishing schedule recommendations.
- Content format recommendations.
- Campaign generation.
- Dashboard visualization.
- JSON and CSV report exports.
- Persistent SQLite storage.
- Functional testing and evaluation.

### 5.2 Supported Platforms

- Instagram
- Facebook
- LinkedIn

### 5.3 Supported Content Formats

- Image posts
- Carousel posts
- Video posts

### 5.4 Scope Exclusions

The current implementation does not include:

- Live social media account authentication.
- Automated publishing to social media platforms.
- Real-time social media data synchronization.
- Unauthorized social media scraping.
- Automated rendering of generated video scripts.
- Production-scale multi-user deployment.
- Independent real-world brand evaluation.

The demonstration uses uploaded or locally generated historical data rather than live social media API ingestion.

---

## 6. Functional Requirements

| ID | Functional Requirement |
|---|---|
| FR01 | Load historical social media datasets |
| FR02 | Validate required dataset attributes |
| FR03 | Clean and preprocess historical records |
| FR04 | Analyze captions and hashtags |
| FR05 | Analyze image objects, colors, and visual themes |
| FR06 | Analyze video metadata, hooks, and storytelling |
| FR07 | Extract a comprehensive brand voice profile |
| FR08 | Calculate historical brand consistency scores |
| FR09 | Identify inconsistent brand communication |
| FR10 | Generate platform-specific social media content |
| FR11 | Generate video scripts and storyboards |
| FR12 | Detect duplicate and similar content |
| FR13 | Predict potential engagement rates |
| FR14 | Recommend relevant hashtags |
| FR15 | Recommend publishing schedules |
| FR16 | Recommend effective content formats |
| FR17 | Generate ten brand-aligned campaign concepts |
| FR18 | Visualize historical and predicted performance |
| FR19 | Store analysis results and generated content |
| FR20 | Export structured reports |

---

## 7. Non-Functional Requirements

| Requirement | Implementation Approach |
|---|---|
| Usability | Interactive Streamlit dashboard |
| Maintainability | Modular Python architecture |
| Reliability | Input validation and exception handling |
| Data persistence | SQLite database |
| Security | Environment-based API key management |
| Performance | Cached analysis results |
| Reproducibility | Seeded synthetic dataset generation |
| Explainability | Component scores and evaluation reports |
| Extensibility | Independent processing modules |
| Transparency | Explicit AI and dataset limitations |

These are implementation design goals. Production-scale performance, security, and scalability have not been independently benchmarked.

---

## 8. Technology Stack

### 8.1 Programming Language

Python is used for application development, AI integration, machine learning, data processing, and backend functionality.

### 8.2 Technology Components

| Technology | Application |
|---|---|
| Python | Core programming language |
| Streamlit | Web application and dashboard |
| Google Gemini API | Multimodal AI and content generation |
| Gemini Embeddings | Semantic text representation |
| OpenCV | Image and video processing |
| Pillow | Image manipulation |
| Pandas | Dataset processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and similarity analysis |
| Random Forest | Engagement prediction |
| TF-IDF | Text representation |
| Cosine Similarity | Content similarity calculation |
| K-Means | Dominant color extraction |
| Plotly | Interactive visualization |
| SQLite | Persistent database |
| Pydantic | AI response schema validation |
| Python-dotenv | Environment configuration |
| Pytest | Functional testing |
| Git | Version control |
| GitHub | Source code repository |

### 8.3 AI Configuration

The project uses configurable Gemini models.

```env
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

Model availability depends on the Gemini API configuration and account permissions.

---

## 9. System Architecture

The system follows a modular architecture consisting of six major layers.

### 9.1 Architecture Diagram

```mermaid
flowchart TD

    A[Historical Social Media Dataset]

    A --> B[Data Ingestion Layer]

    B --> C[Text Analysis]
    B --> D[Image Analysis]
    B --> E[Video Analysis]
    B --> F[Historical Engagement Data]

    C --> G[Multimodal Intelligence Engine]
    D --> G
    E --> G

    G --> H[Brand Voice Extraction]
    H --> I[Brand Consistency Analysis]

    H --> J[AI Content Generation]
    J --> K[Similarity Detection]

    F --> L[Engagement Prediction]
    F --> M[Intelligent Recommendations]

    H --> N[Campaign Generator]
    K --> N
    L --> N
    M --> N

    G --> O[(SQLite Database)]
    I --> O
    J --> O
    L --> O
    N --> O

    O --> P[Streamlit Dashboard]

    P --> Q[JSON and CSV Reports]
```

### 9.2 Data Layer

Responsible for:

- Historical datasets.
- Generated images.
- Generated videos.
- SQLite storage.
- Evaluation reports.
- Machine learning artifacts.

### 9.3 Processing Layer

Responsible for:

- Dataset validation.
- Data cleaning.
- Feature extraction.
- Image processing.
- Video processing.
- Statistical analysis.

### 9.4 Artificial Intelligence Layer

Responsible for:

- Gemini-based text understanding.
- Image understanding.
- Video understanding.
- Brand voice extraction.
- Content generation.
- Campaign generation.

### 9.5 Machine Learning Layer

Responsible for:

- TF-IDF vectorization.
- Cosine similarity.
- Dominant color clustering.
- Engagement prediction.
- Model evaluation.

### 9.6 Presentation Layer

Responsible for:

- Dashboard visualization.
- Interactive user controls.
- Content exploration.
- Report generation.
- Downloadable results.

---

## 10. System Workflow

```mermaid
flowchart TD

    A[Start] --> B[Load Historical Dataset]

    B --> C{Dataset Valid?}

    C -->|No| D[Display Validation Errors]
    D --> B

    C -->|Yes| E[Clean and Store Dataset]

    E --> F[Perform Text Analysis]
    E --> G[Perform Image Analysis]
    E --> H[Perform Video Analysis]

    F --> I[Store Multimodal Results]
    G --> I
    H --> I

    I --> J[Extract Brand Voice]

    J --> K[Calculate Brand Consistency]

    K --> L[Generate AI Content]

    L --> M[Evaluate Content Similarity]

    M --> N[Predict Engagement]

    N --> O[Generate Recommendations]

    O --> P[Generate Campaign Concepts]

    P --> Q[Visualize and Export Results]

    Q --> R[End]
```

---

## 11. Dataset Description

### 11.1 Dataset Overview

The project uses a synthetic historical social media dataset representing EcoBloom.

EcoBloom is an environmentally conscious lifestyle brand promoting:

- Sustainability.
- Zero-waste practices.
- Eco-friendly products.
- Ethical consumption.
- Mindful living.
- Environmental awareness.

The dataset was generated programmatically using a fixed random seed of 42.

### 11.2 Dataset Statistics

| Attribute | Value |
|---|---:|
| Historical posts | 100 |
| Brands | 1 |
| Platforms | 3 |
| Images | 100 |
| Videos | 23 |
| Image-format posts | 54 |
| Carousel-format posts | 23 |
| Video-format posts | 23 |
| Brand-aligned posts | 90 |
| Deliberately inconsistent posts | 10 |

### 11.3 Platform Distribution

| Platform | Number of Posts |
|---|---:|
| Instagram | 30 |
| Facebook | 24 |
| LinkedIn | 46 |
| Total | 100 |

### 11.4 Dataset Attributes

| Attribute | Description |
|---|---|
| post_id | Unique historical post identifier |
| brand_name | Name of the associated brand |
| platform | Social media platform |
| published_at | Historical publishing timestamp |
| content_format | Image, Carousel, or Video |
| caption | Historical post caption |
| hashtags | Associated hashtags |
| image_path | Relative image file path |
| video_path | Relative video file path |
| likes | Number of likes |
| comments | Number of comments |
| shares | Number of shares |
| saves | Number of saves |
| impressions | Total impressions |
| reach | Total reached accounts |
| engagement_rate | Calculated engagement percentage |

### 11.5 Synthetic Media Generation

Images were generated programmatically using Pillow.

The generated visual assets include:

- Brand-related text.
- Product illustrations.
- Sustainability-related themes.
- Consistent brand color palettes.
- Deliberately inconsistent visual palettes.

Video assets were generated using OpenCV.

The demonstration videos contain simple visual motion and zoom effects.

Carousel posts are represented by a single representative image rather than a complete multi-image carousel.

### 11.6 Evaluation Labels

The evaluation dataset contains:

- Post identifier.
- Content topic.
- Ground-truth inconsistency label.

The labels identify ten deliberately inconsistent historical posts.

The evaluation labels are stored separately from the historical post dataset.

### 11.7 Historical Engagement Statistics

| Metric | Value |
|---|---:|
| Total likes | 30,976 |
| Total comments | 2,873 |
| Total shares | 3,011 |
| Total saves | 3,867 |
| Total interactions | 40,727 |
| Total reach | 786,434 |
| Total impressions | 1,034,866 |
| Average engagement rate | 5.16% |

### 11.8 Engagement Rate Calculation

The engagement rate is calculated using:

```text
Engagement Rate (%) =
((Likes + Comments + Shares + Saves) / Reach) Ã— 100
```

Records with zero reach are handled to avoid division-by-zero errors.

### 11.9 Dataset Limitations

The dataset is synthetic and does not represent actual social media users or verified commercial brand performance.

Engagement patterns were intentionally simulated, including higher engagement tendencies for video and carousel formats.

Consequently, historical recommendations and machine learning predictions must be interpreted as demonstration results.

---

## 12. Data Ingestion and Preprocessing

### 12.1 Module

```text
modules/ingestion.py
```

### 12.2 Purpose

The ingestion module loads, validates, cleans, and stores historical social media records.

### 12.3 Processing Steps

1. Load the historical CSV dataset.
2. Validate required columns.
3. Validate platform names.
4. Validate publishing timestamps.
5. Validate engagement-related numerical attributes.
6. Normalize platform names.
7. Handle missing numerical values.
8. Remove duplicate post identifiers.
9. Calculate engagement rates.
10. Insert or update records in SQLite.
11. Generate dataset summary statistics.

### 12.4 Major Functions

| Function | Purpose |
|---|---|
| load_dataset() | Load CSV records |
| validate_dataset() | Validate dataset structure |
| clean_dataset() | Clean and normalize records |
| ingest_dataset() | Store historical posts |
| get_all_posts() | Retrieve historical records |
| get_dataset_summary() | Calculate dataset statistics |

### 12.5 Data Ingestion Dashboard

The dashboard provides:

- Demo dataset loading.
- Custom CSV upload.
- Dataset summary.
- Platform filtering.
- Content format filtering.
- Caption and hashtag search.
- Filtered dataset export.

Custom CSV ingestion supports structured metadata. Associated media must be available through the supported local media paths.

---

## 13. Multimodal Analysis Engine

The multimodal engine combines text, image, and video understanding.

### 13.1 Text Analysis

**Module:**

```text
modules/text_analysis.py
```

#### Purpose

To extract semantic, linguistic, and marketing-related characteristics from historical captions and hashtags.

#### Processing Method

1. Retrieve the historical post.
2. Extract caption and hashtag information.
3. Calculate local text statistics.
4. Construct a structured Gemini prompt.
5. Request AI-based analysis.
6. Parse the returned JSON response.
7. Validate the response using Pydantic.
8. Store the result in SQLite.

#### Extracted Features

- Sentiment.
- Sentiment score.
- Tone.
- Writing style.
- Key message.
- Content themes.
- Keywords.
- Target audience.
- Audience relevance.
- Hashtag relevance.
- Call to action.
- Promotional intensity.
- Strengths.
- Weaknesses.
- Recommendations.

#### Local Text Statistics

- Character count.
- Word count.
- Hashtag count.
- Unique words.
- Exclamation count.
- Question count.

#### Major Functions

| Function | Purpose |
|---|---|
| extract_hashtags() | Extract hashtag tokens |
| get_text_statistics() | Calculate text statistics |
| parse_json_response() | Parse structured AI responses |
| analyze_caption() | Perform caption analysis |
| analyze_post() | Analyze and cache historical posts |
| analyze_hashtag_frequency() | Calculate hashtag frequencies |

---

### 13.2 Image Analysis

**Module:**

```text
modules/image_analysis.py
```

#### Purpose

To identify visual themes, objects, dominant colors, design characteristics, and brand elements.

#### Processing Method

1. Validate the image path.
2. Load the image.
3. Extract image metadata.
4. Calculate local visual statistics.
5. Extract dominant colors using K-Means.
6. Send image content to Gemini.
7. Parse and validate the AI response.
8. Combine local and AI-generated features.
9. Store the result.

#### Extracted Features

- Image description.
- Objects.
- Visual themes.
- Brand elements.
- Visible text.
- Design style.
- Visual tone.
- Composition.
- Visual quality score.
- Strengths and weaknesses.
- Design recommendations.

#### Image Statistics

- Width.
- Height.
- Aspect ratio.
- Brightness.
- Contrast.
- Saturation.
- Sharpness.
- File size.

#### Dominant Color Extraction

K-Means clustering is used to group image pixels into representative color clusters.

The optimization objective is:

```text
J = Î£ ||xi - Î¼c(i)||Â²
```

Where:

- xi represents an image pixel.
- Î¼c(i) represents the centroid of the assigned cluster.
- J represents the total within-cluster squared distance.

The image is resized before clustering to reduce computational requirements.

Each dominant color is represented using:

- RGB values.
- HEX color code.
- Percentage of represented pixels.

#### Sharpness Estimation

Image sharpness is estimated using the variance of the Laplacian.

Higher values generally indicate stronger edge information, although the result is not a universal measure of visual quality.

#### Major Functions

| Function | Purpose |
|---|---|
| resolve_image_path() | Validate local image paths |
| extract_dominant_colors() | Identify dominant colors |
| get_image_statistics() | Calculate image statistics |
| analyze_image() | Perform multimodal image analysis |
| analyze_post_image() | Analyze and cache historical images |

---

### 13.3 Video Analysis

**Module:**

```text
modules/video_analysis.py
```

#### Purpose

To understand historical video content, storytelling characteristics, opening hooks, visual elements, and potential engagement.

#### Processing Method

1. Validate the video path.
2. Load the video using OpenCV.
3. Extract video metadata.
4. Extract representative keyframes.
5. Estimate motion intensity.
6. Submit supported video content to Gemini.
7. Validate the returned analysis.
8. Store the result.

#### Video Metadata

- Duration.
- Frames per second.
- Frame count.
- Width.
- Height.
- Aspect ratio.
- File size.

#### Video Duration Formula

```text
Duration = Total Frame Count / Frames Per Second
```

#### Keyframe Extraction

Representative frames are selected at evenly spaced positions throughout the video.

The default implementation extracts five representative keyframes.

#### Motion Analysis

Consecutive grayscale frames are compared using absolute pixel differences.

```text
Motion Percentage =
(Mean Absolute Pixel Difference / 255) Ã— 100
```

Motion is categorized using heuristic thresholds.

| Motion Percentage | Classification |
|---|---|
| Below 2% | Low |
| 2% to below 10% | Medium |
| 10% and above | High |

#### AI-Extracted Video Features

- Video description.
- Video theme.
- Objects.
- Brand elements.
- Storytelling style.
- Opening hook.
- Hook score.
- Pacing.
- Visual tone.
- Target audience.
- Call to action.
- Engagement potential.
- Improvement recommendations.

#### Major Functions

| Function | Purpose |
|---|---|
| resolve_video_path() | Validate local video paths |
| get_video_metadata() | Extract video metadata |
| extract_keyframes() | Extract representative frames |
| analyze_motion() | Estimate visual motion |
| analyze_video() | Perform Gemini video analysis |
| analyze_post_video() | Analyze and cache historical videos |

The implementation applies a local video size limit of 15 MB for inline AI processing.

---

### 13.4 Integrated Multimodal Processing

**Module:**

```text
modules/multimodal_analysis.py
```

The integrated engine coordinates all applicable analysis modules.

For each historical post:

- Text analysis is performed.
- Image analysis is performed when image media is available.
- Video analysis is performed when video media is available.

#### Processing Status

| Status | Description |
|---|---|
| Completed | All applicable analyses succeeded |
| Partial | Some applicable analyses succeeded |
| Failed | No applicable analysis succeeded |

#### Caching Strategy

Before making an API request, the engine checks whether a valid stored result already exists.

If a result exists, the cached result is reused unless forced regeneration is requested.

This reduces:

- API usage.
- Repeated computation.
- Processing time.
- Unnecessary generation requests.

#### Batch Execution

```bash
python -m modules.multimodal_analysis --all --delay 5
```

#### Final Multimodal Results

| Analysis Type | Completed | Total | Coverage |
|---|---:|---:|---:|
| Text | 100 | 100 | 100% |
| Image | 100 | 100 | 100% |
| Video | 23 | 23 | 100% |
| Overall | 223 | 223 | 100% |

All 100 historical posts were fully analyzed.

---

## 14. Brand Voice Extraction

### 14.1 Module

```text
modules/brand_voice.py
```

### 14.2 Purpose

To automatically identify the dominant communication characteristics of a brand from historical social media content.

### 14.3 Input Features

- Historical captions.
- Historical hashtags.
- Content formats.
- Social media platforms.
- Engagement statistics.
- Extracted text tones.
- Content themes.
- Dominant image colors.
- Visual themes.
- Available video analysis evidence.

### 14.4 Methodology

1. Retrieve historical posts belonging to the selected brand.
2. Collect available multimodal analysis results.
3. Aggregate recurring communication characteristics.
4. Aggregate visual identity characteristics.
5. Construct a structured brand extraction prompt.
6. Generate the brand profile using Gemini.
7. Validate the response.
8. Store the profile in SQLite.

### 14.5 Extracted Brand Profile Attributes

- Brand name.
- Brand identity.
- Personality.
- Primary tone.
- Secondary tones.
- Writing style.
- Core values.
- Target audience.
- Content pillars.
- Preferred vocabulary.
- Vocabulary to avoid.
- Messaging guidelines.
- Visual identity.
- Preferred calls to action.
- Brand voice summary.

### 14.6 Final Extracted EcoBloom Profile

**Brand identity:**

EcoBloom is an environmentally conscious lifestyle brand dedicated to promoting sustainability, zero-waste habits, and mindful everyday choices through educational, community-focused, and inspiring messaging.

**Primary tone:**

Inspirational.

**Secondary tones:**

- Encouraging.
- Welcoming.
- Engaging.

**Brand personality:**

- Inspirational.
- Encouraging.
- Conscious.
- Community-oriented.
- Mindful.

**Core values:**

- Environmental sustainability.
- Zero waste.
- Conscious living.
- Community building.
- Ecological preservation.

**Content pillars:**

- Sustainability and conservation.
- Zero-waste practices.
- Eco-friendly living and products.
- Community engagement.

**Preferred vocabulary:**

- Sustainable.
- Green.
- Conscious.
- Earth-friendly.
- Planet.
- Zero waste.
- Mindful choices.
- Future generations.

**Vocabulary to avoid:**

- Buy now.
- Sale.
- Hurry up.
- Cheap.
- Throw away.

### 14.7 Extracted Visual Identity

| Color | HEX Code |
|---|---|
| Sage Green | #A8D5BA |
| Warm Cream | #FFF8E7 |
| Beige | #F5F5DC |
| Pale Green | #E8F5E9 |
| Soft Cream | #FEF8E6 |

### 14.8 Brand Evidence Coverage

| Evidence Type | Available Results |
|---|---:|
| Historical posts | 100 |
| Text analyses | 100 |
| Image analyses | 100 |
| Video analyses | 23 |

The final brand profile was refreshed after completing all multimodal analysis operations.

---

## 15. Brand Consistency Analysis

### 15.1 Module

```text
modules/brand_consistency.py
```

### 15.2 Purpose

To evaluate how closely historical social media content aligns with the extracted brand identity.

### 15.3 Scoring Components

| Component | Weight |
|---|---:|
| TF-IDF-based textual alignment | 40% |
| Vocabulary alignment | 20% |
| Tone alignment | 20% |
| Visual alignment | 20% |

### 15.4 Weighted Consistency Formula

When all components are available:

```text
Consistency Score =
(0.40 Ã— Textual Alignment)
+ (0.20 Ã— Vocabulary Alignment)
+ (0.20 Ã— Tone Alignment)
+ (0.20 Ã— Visual Alignment)
```

When evidence is missing, the score is normalized using the available component weights.

```text
Consistency Score =
Î£(Available Weight Ã— Component Score)
/
Î£(Available Weights)
```

### 15.5 Textual Alignment

TF-IDF vectorization is used to compare historical captions and hashtags against the extracted brand profile.

The brand reference text contains:

- Brand identity.
- Brand voice summary.
- Core values.
- Content pillars.
- Preferred vocabulary.

Cosine similarity measures lexical alignment between the historical content and brand reference.

The resulting similarity is scaled and clipped to produce a score between 0 and 100.

This component measures lexical alignment rather than complete semantic understanding.

### 15.6 Vocabulary Alignment

Vocabulary scoring begins with a neutral base score of 50.

```text
Vocabulary Score =
50 + (15 Ã— Preferred Matches)
   - (30 Ã— Avoided Matches)
```

The result is clipped to the range of 0 to 100.

### 15.7 Tone Alignment

The extracted historical post tone is compared against the primary and secondary brand tones.

The heuristic assigns:

- Higher scores for matching tone terms.
- Lower scores for negative tone evidence.
- Intermediate scores when no direct match is identified.

### 15.8 Visual Alignment

Dominant image colors are compared against the extracted brand palette.

RGB Euclidean distance is used:

```text
Distance =
sqrt((R1-R2)Â² + (G1-G2)Â² + (B1-B2)Â²)
```

Each image color is compared with its nearest brand palette color.

The visual score is calculated using the color distances and dominant color percentages.

### 15.9 Evidence Coverage

Evidence coverage represents the percentage of scoring component weights for which valid evidence is available.

```text
Evidence Coverage =
Sum of Available Component Weights Ã— 100
```

The current consistency formula uses textual, vocabulary, tone, and image-based visual components. Video analysis contributes to the wider multimodal system but does not have a separate weighted consistency component.

### 15.10 Classification Thresholds

| Score | Classification |
|---|---|
| 45 and above | Consistent |
| 25 to below 45 | Needs Improvement |
| Below 25 | Inconsistent |

The thresholds were calibrated using the synthetic EcoBloom dataset.

### 15.11 Initial and Final Results

| Metric | Initial | Final |
|---|---:|---:|
| Historical posts | 100 | 100 |
| Consistent posts | 57 | 90 |
| Needs improvement | 33 | 0 |
| Inconsistent posts | 10 | 10 |
| Average consistency score | 44.07 | 54.01 |
| Average evidence coverage | 81% | 100% |

### 15.12 Detected Inconsistent Posts

| Post ID | Final Consistency Score |
|---|---:|
| POST_004 | 17.61 |
| POST_014 | 15.28 |
| POST_015 | 19.67 |
| POST_018 | 14.03 |
| POST_029 | 20.22 |
| POST_032 | 14.69 |
| POST_036 | 20.03 |
| POST_082 | 17.13 |
| POST_087 | 15.63 |
| POST_095 | 21.66 |

All ten deliberately inconsistent posts were identified.

### 15.13 Evaluation Limitation

The consistency scoring thresholds were selected using the same synthetic dataset used for evaluation.

Therefore, the resulting classification metrics represent calibration dataset performance rather than independent test accuracy.

---

## 16. AI Content Generation

### 16.1 Module

```text
modules/content_generator.py
```

### 16.2 Purpose

To generate platform-specific social media content aligned with the extracted brand profile.

### 16.3 Input Parameters

- Brand name.
- Social media platform.
- Content topic.
- Content type.
- Marketing objective.
- Additional user instructions.

### 16.4 Supported Content Types

- Social media posts.
- Carousel content.
- Short video content.
- Product promotion.
- Brand awareness.
- Educational content.
- Campaign announcements.

### 16.5 Platform Adaptation

| Platform | Content Strategy |
|---|---|
| Instagram | Concise hooks, visual storytelling, relevant hashtags |
| Facebook | Conversational and community-focused messaging |
| LinkedIn | Professional, informative, and value-driven messaging |

### 16.6 Generation Workflow

```mermaid
flowchart TD

    A[User Content Request] --> B[Retrieve Brand Profile]

    B --> C[Apply Platform Guidelines]

    C --> D[Construct Structured Prompt]

    D --> E[Gemini Content Generation]

    E --> F[Parse JSON Response]

    F --> G[Pydantic Validation]

    G --> H[Store Generated Content]

    H --> I[Similarity Evaluation]

    I --> J[Display and Export Content]
```

### 16.7 Generated Output Attributes

- Title.
- Caption.
- Hooks.
- Hashtags.
- Call to action.
- Target audience.
- Visual concept.
- Design guidelines.
- Video script.
- Storyboard.
- Recommended publishing time.
- Recommended content format.
- Brand alignment explanation.
- Brand alignment score.

### 16.8 Storyboard Structure

Each storyboard scene contains:

- Scene number.
- Duration.
- Visual description.
- Narration.
- On-screen text.

### 16.9 Brand Alignment Estimation

Gemini generates a brand alignment estimate between 0 and 100 based on the extracted brand profile.

This is an LLM-estimated score rather than an independently calibrated measurement.

### 16.10 Generation Limitations

The platform generates content concepts, scripts, and storyboard descriptions rather than rendered videos.

Exact compliance with arbitrary user instructions, such as a requested scene count, is not guaranteed by the current content generation schema.

Generated content should be reviewed before publication.

---

## 17. Similarity and Originality Detection

### 17.1 Module

```text
modules/similarity.py
```

### 17.2 Purpose

To identify duplicate or highly similar generated content by comparing it against historical posts and previously generated content.

### 17.3 Text Normalization

Before comparison, text is normalized through:

- Lowercase conversion.
- URL removal.
- Punctuation normalization.
- Whitespace normalization.

### 17.4 TF-IDF Vectorization

Term Frequency-Inverse Document Frequency converts text into numerical vectors.

```text
TF-IDF(t,d) = TF(t,d) Ã— IDF(t)
```

Where:

- TF represents term frequency.
- IDF represents inverse document frequency.
- t represents a term.
- d represents a document.

The implementation uses unigram and bigram features.

### 17.5 Cosine Similarity

```text
Cosine Similarity =
(A Â· B) / (||A|| Ã— ||B||)
```

Where:

- A represents the generated content vector.
- B represents the reference content vector.

Higher similarity values indicate greater textual overlap.

### 17.6 Semantic Similarity

Gemini embeddings are optionally used to represent the semantic characteristics of generated and reference content.

The lexical similarity engine first identifies the most relevant reference candidates.

Semantic comparison is then performed on the shortlisted candidates.

### 17.7 Hybrid Similarity Formula

When semantic comparison succeeds:

```text
Hybrid Similarity =
(0.40 Ã— Lexical Similarity)
+ (0.60 Ã— Semantic Similarity)
```

Exact normalized duplicates receive a similarity score of 1.0.

When semantic processing is unavailable, the system falls back to lexical similarity.

### 17.8 Similarity Classification

| Similarity | Classification |
|---|---|
| Exact normalized match | Exact Duplicate |
| 85% and above | High Similarity |
| 65% to below 85% | Moderate Similarity |
| Below 65% | Low Similarity |

### 17.9 Originality Calculation

```text
Originality Score =
(1 - Maximum Similarity) Ã— 100
```

### 17.10 Reference Content

The comparison database includes:

- Historical social media captions.
- Previously generated social media captions.

The currently evaluated generated content is excluded from its own comparison references.

### 17.11 Functional Evaluation

| Test Case | Result |
|---|---|
| Exact duplicate detection | Passed |
| Case-insensitive comparison | Passed |
| Punctuation normalization | Passed |
| Unrelated content detection | Passed |
| Original content comparison | Passed |
| Self-match exclusion | Passed |
| Semantic embedding integration | Passed |

**Total tests:** 7

**Passed:** 7

**Failed:** 0

**Functional pass rate:** 100%

### 17.12 Limitations

Similarity scores are heuristic estimates.

Low lexical similarity does not guarantee that two pieces of content express different concepts.

Semantic comparison is restricted to shortlisted reference candidates and does not independently verify complete creative originality.

---

## 18. Engagement Prediction Model

### 18.1 Module

```text
modules/performance.py
```

### 18.2 Purpose

To estimate the potential engagement rate of proposed social media content before publication.

### 18.3 Selected Algorithm

Random Forest Regressor.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a numerical prediction.

### 18.4 Prediction Formula

```text
Predicted Engagement =
(1 / T) Ã— Î£ TreePrediction(i)
```

Where:

- T represents the number of decision trees.
- TreePrediction(i) represents the prediction of an individual tree.

### 18.5 Input Features

| Feature | Type |
|---|---|
| platform | Categorical |
| content_format | Categorical |
| caption_length | Numerical |
| word_count | Numerical |
| hashtag_count | Numerical |
| publishing_hour | Numerical |
| day_of_week | Numerical |

### 18.6 Target Variable

```text
engagement_rate
```

Post-publication metrics such as likes, comments, shares, saves, impressions, and reach are excluded from model input features.

This avoids directly exposing the target calculation components during prediction.

### 18.7 Feature Preprocessing

- Parse publishing timestamps.
- Extract publishing hour.
- Extract day of the week.
- Calculate caption length.
- Calculate word count.
- Count unique hashtags.
- Handle missing values.
- Remove invalid target values.
- One-hot encode categorical attributes.

### 18.8 Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| Number of estimators | 200 |
| Maximum depth | 8 |
| Minimum samples split | 4 |
| Minimum samples leaf | 2 |
| Random state | 42 |
| Parallel processing | Enabled |

### 18.9 Training and Testing

The historical dataset is sorted chronologically.

| Dataset | Samples |
|---|---:|
| Total samples | 100 |
| Training samples | 80 |
| Testing samples | 20 |

The earliest 80% of records are used for training.

The latest 20% are used for evaluation.

After evaluation, the model is retrained on the complete historical dataset for demonstration predictions.

### 18.10 Evaluation Metrics

#### Mean Absolute Error

```text
MAE = (1/n) Ã— Î£ |Actual - Predicted|
```

#### Root Mean Squared Error

```text
RMSE = sqrt((1/n) Ã— Î£(Actual - Predicted)Â²)
```

#### Coefficient of Determination

```text
RÂ² = 1 - (Residual Sum of Squares / Total Sum of Squares)
```

### 18.11 Final Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 1.9391 |
| RMSE | 2.1635 |
| RÂ² | 0.2039 |

MAE and RMSE are expressed in engagement percentage points.

### 18.12 Baseline Comparison

The baseline predicts the mean engagement rate of the training dataset.

| Metric | Random Forest | Mean Baseline |
|---|---:|---:|
| MAE | 1.9391 | 1.8827 |
| RMSE | 2.1635 | 2.4249 |

The Random Forest model reduces RMSE compared with the baseline but produces a slightly higher MAE.

The model therefore demonstrates modest predictive capability rather than consistently superior predictive performance.

### 18.13 Feature Importance

| Feature | Importance |
|---|---:|
| Caption length | 25.73% |
| Video format | 19.91% |
| Day of week | 12.32% |
| Word count | 11.91% |
| Publishing hour | 11.72% |
| Image format | 5.24% |
| LinkedIn platform | 3.77% |
| Facebook platform | 3.14% |
| Hashtag count | 2.63% |
| Instagram platform | 2.56% |
| Carousel format | 1.07% |

Feature importance represents the contribution of features within the fitted model and does not establish causal relationships.

### 18.14 Example Prediction

For a demonstration Instagram content request:

| Format | Predicted Engagement |
|---|---:|
| Video | 5.03% |
| Carousel | 3.88% |
| Image | 3.53% |

### 18.15 Model Persistence

The trained model is stored in:

```text
data/processed/performance_model.pkl
```

Evaluation results are stored in:

```text
data/processed/performance_evaluation.json
```

Held-out predictions are stored in:

```text
data/processed/performance_predictions.csv
```

### 18.16 Functional Evaluation

| Metric | Result |
|---|---:|
| Functional tests | 12 |
| Passed | 12 |
| Failed | 0 |
| Functional pass rate | 100% |

### 18.17 Model Limitations

- Small training dataset.
- Synthetic engagement values.
- Limited historical time period.
- No independent real-world evaluation.
- Limited explanatory features.
- No direct audience demographic information.
- No external trend information.

Predicted engagement rates are estimates and should not be interpreted as guaranteed outcomes.

---

## 19. Intelligent Recommendation Engine

### 19.1 Module

```text
modules/recommendations.py
```

### 19.2 Purpose

To provide data-driven recommendations using historical engagement patterns.

### 19.3 Hashtag Recommendation

The hashtag recommendation engine evaluates:

- Topic relevance.
- Historical engagement.
- Usage frequency.

### 19.4 Recommendation Formula

```text
Recommendation Score =
(0.45 Ã— Topic Relevance)
+ (0.35 Ã— Engagement Performance)
+ (0.20 Ã— Usage Frequency)
```

The component values are normalized to comparable ranges before weighted combination.

### 19.5 Recommendation Weights

| Component | Weight |
|---|---:|
| Topic relevance | 45% |
| Engagement performance | 35% |
| Usage frequency | 20% |

### 19.6 Example Recommended Hashtags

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

### 19.7 Publishing Schedule Recommendation

Historical posts are grouped according to:

- Publishing hour.
- Day of the week.
- Combined day and hour.

Average engagement, median engagement, and supporting post counts are calculated.

Groups with insufficient historical observations are excluded according to the selected minimum sample threshold.

### 19.8 Instagram Publishing Recommendations

#### Best Observed Hours

| Hour | Average Engagement | Supporting Posts |
|---|---:|---:|
| 20:00 | 6.09% | 6 |
| 12:00 | 5.56% | 5 |
| 08:00 | 5.42% | 4 |
| 10:00 | 5.07% | 5 |
| 15:00 | 5.01% | 7 |

#### Best Observed Days

| Day | Average Engagement | Supporting Posts |
|---|---:|---:|
| Tuesday | 6.87% | 3 |
| Friday | 6.66% | 6 |
| Sunday | 5.85% | 5 |
| Wednesday | 5.37% | 2 |
| Monday | 4.43% | 6 |

#### Best Observed Combined Time Slot

```text
Friday at 15:00
```

Average historical engagement: 7.33%.

Supporting historical posts: 2.

### 19.9 Content Format Recommendation

| Instagram Format | Average Engagement | Posts |
|---|---:|---:|
| Video | 7.31% | 7 |
| Carousel | 4.84% | 8 |
| Image | 4.56% | 15 |

### 19.10 Platform Strategy

| Platform | Average Engagement | Posts |
|---|---:|---:|
| Facebook | 5.75% | 24 |
| Instagram | 5.27% | 30 |
| LinkedIn | 4.78% | 46 |

### 19.11 Recommendation Limitations

Recommendations are based on observed historical associations rather than causal analysis.

The demonstration dataset contains small sample groups and synthetic engagement values.

The historical timestamp timezone is unspecified.

Recommended publishing times therefore require further real-world validation.

---

## 20. Advanced Campaign Generation

### 20.1 Module

```text
modules/campaign_generator.py
```

### 20.2 Purpose

To analyze 100 historical social media posts and generate ten distinct brand-aligned campaign concepts.

### 20.3 Campaign Generation Inputs

- Extracted brand profile.
- Historical captions.
- Historical hashtags.
- Historical engagement statistics.
- Best-performing historical posts.
- Platform performance.
- Content format performance.
- Publishing recommendations.
- Campaign objective.
- Campaign theme.
- Additional instructions.

### 20.4 Generation Workflow

```mermaid
flowchart TD

    A[100 Historical Posts] --> B[Collect Historical Insights]

    B --> C[Retrieve Brand Profile]

    C --> D[Construct Campaign Prompt]

    D --> E[Gemini Campaign Generation]

    E --> F[Validate Ten Campaign Concepts]

    F --> G[Historical Similarity Evaluation]

    G --> H[Internal Campaign Similarity Evaluation]

    H --> I[Engagement Prediction]

    I --> J[Hashtag and Publishing Recommendations]

    J --> K[Store Campaign Collection]

    K --> L[Dashboard and Report Export]
```

### 20.5 Campaign Attributes

Each generated campaign includes:

- Campaign identifier.
- Campaign name.
- Campaign concept.
- Platform.
- Content format.
- Marketing objective.
- Target audience.
- Content pillar.
- Caption.
- Opening hooks.
- Hashtags.
- Call to action.
- Visual concept.
- Design guidelines.
- Video script.
- Storyboard.
- Brand alignment explanation.
- Brand alignment estimate.
- Originality explanation.
- Historical performance insight.
- Success metrics.
- Predicted engagement.
- Publishing recommendation.

### 20.6 Campaign Validation

The system validates:

- Exactly ten campaign concepts.
- Unique campaign names.
- Supported social media platforms.
- Supported content formats.
- Non-empty captions.
- Required hooks and hashtags.
- Video scripts for video concepts.
- Three to five storyboard scenes for video concepts.
- Valid brand alignment scores.
- Valid originality scores.
- Valid engagement predictions where available.

### 20.7 Campaign Originality

Campaign originality is estimated by comparing generated campaign content against:

- Historical social media posts.
- Previously generated social media content.
- Other concepts within the current campaign collection.

The maximum similarity value is used to calculate originality.

```text
Campaign Originality =
(1 - Maximum Similarity) Ã— 100
```

Campaign originality evaluation uses lexical similarity.

### 20.8 Generated Campaign Concepts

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

### 20.9 Individual Campaign Evaluation

| Campaign | Brand Alignment | Originality | Predicted Engagement |
|---|---:|---:|---:|
| CAMP_001 | 98% | 71.49% | 7.18% |
| CAMP_002 | 96% | 88.07% | 5.90% |
| CAMP_003 | 95% | 91.99% | 4.64% |
| CAMP_004 | 97% | 82.14% | 7.18% |
| CAMP_005 | 94% | 86.01% | 5.90% |
| CAMP_006 | 99% | 80.34% | 7.18% |
| CAMP_007 | 96% | 88.25% | 4.64% |
| CAMP_008 | 97% | 71.08% | 6.90% |
| CAMP_009 | 95% | 79.43% | 5.56% |
| CAMP_010 | 96% | 70.35% | 4.64% |

### 20.10 Campaign Summary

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
| Average brand alignment estimate | 96.30% |
| Average lexical originality score | 80.91% |
| Average predicted engagement | 5.97% |
| Successful predictions | 10 |
| Campaigns requiring similarity review | 0 |

### 20.11 Campaign Functional Evaluation

| Metric | Result |
|---|---:|
| Functional tests | 22 |
| Passed | 22 |
| Failed | 0 |
| Test pass rate | 100% |

### 20.12 Campaign Report

Campaign collections are stored in SQLite and exported as timestamped JSON reports.

```text
outputs/campaigns/
```

The demonstrated campaign collection was generated before the final multimodal brand profile refresh.

### 20.13 Campaign Limitations

- Brand alignment scores are LLM estimates.
- Originality scores are lexical similarity estimates.
- Engagement predictions are model estimates.
- Previous campaign collections are not exhaustively compared.
- Video outputs are concepts, scripts, and storyboards.
- Actual campaign performance has not been measured.

---

## 21. Database Architecture

### 21.1 Database Technology

SQLite is used for local persistent storage.

Database file:

```text
data/sparkdigi.db
```

### 21.2 Database Tables

| Table | Purpose |
|---|---|
| posts | Historical social media records |
| analysis_results | Cached analysis results |
| brand_profiles | Extracted brand profiles |
| generated_content | AI-generated content |
| performance_predictions | Engagement prediction records |
| campaigns | Generated campaign collections |

### 21.3 Posts Table

| Field | Description |
|---|---|
| post_id | Primary key |
| brand_name | Associated brand |
| platform | Social media platform |
| published_at | Publishing timestamp |
| content_format | Content format |
| caption | Historical caption |
| hashtags | Historical hashtags |
| image_path | Image file path |
| video_path | Video file path |
| likes | Like count |
| comments | Comment count |
| shares | Share count |
| saves | Save count |
| impressions | Impression count |
| reach | Reach count |
| engagement_rate | Engagement percentage |

### 21.4 Analysis Results Table

| Field | Description |
|---|---|
| id | Primary key |
| post_id | Associated historical post |
| analysis_type | Text, image, video, or consistency |
| result_json | Structured analysis result |
| created_at | Creation timestamp |

A unique constraint on post_id and analysis_type prevents duplicate cached analysis entries.

### 21.5 Brand Profiles Table

| Field | Description |
|---|---|
| id | Primary key |
| brand_name | Unique brand name |
| profile_json | Structured brand profile |
| updated_at | Last update timestamp |

### 21.6 Generated Content Table

| Field | Description |
|---|---|
| id | Primary key |
| brand_name | Associated brand |
| platform | Target platform |
| content_type | Generated content category |
| prompt | Generation topic |
| content_json | Generated structured content |
| similarity_score | Similarity result |
| created_at | Creation timestamp |

### 21.7 Performance Predictions Table

| Field | Description |
|---|---|
| id | Primary key |
| platform | Target platform |
| content_format | Proposed content format |
| predicted_engagement | Estimated engagement |
| prediction_json | Prediction details |
| created_at | Creation timestamp |

### 21.8 Campaigns Table

| Field | Description |
|---|---|
| id | Primary key |
| brand_name | Associated brand |
| campaign_name | Campaign collection theme |
| campaign_json | Structured campaign collection |
| created_at | Creation timestamp |

### 21.9 Entity Relationship Diagram

```mermaid
erDiagram

    POSTS ||--o{ ANALYSIS_RESULTS : contains

    POSTS {
        string post_id PK
        string brand_name
        string platform
        string published_at
        string caption
        float engagement_rate
    }

    ANALYSIS_RESULTS {
        int id PK
        string post_id FK
        string analysis_type
        string result_json
        string created_at
    }

    BRAND_PROFILES {
        int id PK
        string brand_name
        string profile_json
        string updated_at
    }

    GENERATED_CONTENT {
        int id PK
        string brand_name
        string platform
        string content_type
        string content_json
        float similarity_score
    }

    PERFORMANCE_PREDICTIONS {
        int id PK
        string platform
        string content_format
        float predicted_engagement
        string prediction_json
    }

    CAMPAIGNS {
        int id PK
        string brand_name
        string campaign_name
        string campaign_json
    }
```

Brand names provide logical associations between brand-related records. These associations are not all implemented as database foreign-key relationships.

### 21.10 Database Utility Functions

```text
utils/database.py
```

Major functions:

- initialize_database()
- get_connection()
- execute_query()
- fetch_all()
- fetch_one()
- save_analysis()
- get_analysis()
- save_brand_profile()
- get_brand_profile()

---

## 22. User Interface Design

### 22.1 Framework

Streamlit is used to develop the interactive dashboard.

### 22.2 Design Theme

| Element | Color |
|---|---|
| Primary background | #0F172A |
| Secondary background | #1E293B |
| Accent color | #8B5CF6 |
| Text color | #F8FAFC |

The interface uses a dark theme with interactive charts, metric cards, tables, filters, and downloadable reports.

### 22.3 Overview Dashboard

Features:

- Historical post count.
- Platform distribution.
- Engagement statistics.
- Content format distribution.
- Historical performance trends.
- Top-performing posts.

![Overview Dashboard](../assets/screenshots/01_overview.png)

### 22.4 Data Ingestion

Features:

- Demo dataset loading.
- CSV upload.
- Dataset validation.
- Platform and format filters.
- Search functionality.
- CSV export.

![Data Ingestion](../assets/screenshots/02_data_ingestion.png)

### 22.5 Multimodal Analysis

Features:

- Analysis coverage metrics.
- Individual post analysis.
- Batch analysis.
- Text analysis results.
- Image analysis results.
- Dominant color visualization.
- Video metadata and keyframes.
- Hashtag frequency analysis.

![Multimodal Analysis](../assets/screenshots/03_multimodal_analysis.png)

### 22.6 Brand Intelligence

Features:

- Extracted brand profile.
- Brand personality.
- Brand voice and vocabulary.
- Visual identity.
- Consistency classification.
- Component scores.
- Evaluation metrics.

![Brand Intelligence](../assets/screenshots/04_brand_intelligence.png)

### 22.7 AI Content Studio

Features:

- Platform selection.
- Content generation.
- Content type selection.
- Marketing objective selection.
- Caption and hashtag generation.
- Video scripts.
- Storyboards.
- Similarity analysis.
- Generated content history.

![AI Content Studio](../assets/screenshots/05_content_studio.png)

### 22.8 Performance Analytics

Features:

- Historical engagement analytics.
- Engagement prediction.
- Format comparison.
- Hashtag intelligence.
- Publishing strategy.
- Model evaluation.
- Prediction history.

![Performance Analytics](../assets/screenshots/06_performance_analytics.png)

### 22.9 Campaign Generator

Features:

- Campaign generation.
- Campaign overview.
- Campaign explorer.
- Video storyboards.
- Performance and originality comparison.
- Campaign history.
- Evaluation and export.

![Campaign Generator](../assets/screenshots/07_campaign_generator.png)

---

## 23. Project Directory Structure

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
â”‚   â”œâ”€â”€ sparkdigi.db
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

The directory structure represents the local implementation. Runtime artifacts may be generated after installation.

The actual `.env` file is intentionally excluded from the documented repository structure.

---

## 24. Installation and Configuration

### 24.1 Prerequisites

- Python.
- Git.
- Internet connectivity.
- Google Gemini API key.
- Supported Python dependencies.

The project was developed using Python 3.14.3.

Compatibility with other Python versions depends on dependency support.

### 24.2 Clone Repository

```bash
git clone https://github.com/harini-3005/SparkDigiAI.git
cd SparkDigiAI
```

### 24.3 Create Virtual Environment

```bash
python -m venv .venv
```

### 24.4 Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 24.5 Install Dependencies

```bash
pip install -r requirements.txt
```

### 24.6 Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

The actual API key must not be committed to version control.

### 24.7 Generate Demonstration Dataset

If the dataset is not already available:

```bash
python data/generate_dataset.py
```

### 24.8 Generate Media Assets

```bash
python data/generate_media.py
```

### 24.9 Ingest Dataset

```bash
python -c "from modules.ingestion import ingest_dataset; ingest_dataset()"
```

### 24.10 Launch Application

```bash
streamlit run app.py
```

Default local application address:

```text
http://localhost:8501
```

### 24.11 Complete Multimodal Analysis

```bash
python -m modules.multimodal_analysis --all --delay 5
```

### 24.12 Extract Brand Profile

```bash
python -m modules.brand_voice
```

### 24.13 Refresh Brand Profile

```bash
python -c "from modules.brand_voice import extract_brand_voice; extract_brand_voice('EcoBloom', force=True)"
```

### 24.14 Run Brand Consistency Analysis

```bash
python -m modules.brand_consistency
```

### 24.15 Train Performance Model

```bash
python -m modules.performance
```

### 24.16 Generate Recommendations

```bash
python -m modules.recommendations
```

### 24.17 Generate Campaign Concepts

```bash
python -m modules.campaign_generator
```

AI-dependent operations require valid credentials, supported model access, and sufficient API quota.

Previously cached results may be reused when available.

---

## 25. Testing Methodology

The project uses multiple testing approaches to evaluate functional correctness, structural validity, classification performance, and predictive performance.

### 25.1 Core Functional Testing

Command:

```bash
python -m pytest tests/test_modules.py -v
```

Test coverage includes:

1. Database table creation.
2. Dataset validation.
3. Historical post count.
4. Unique post identifiers.
5. Supported platforms.
6. Engagement rate validity.
7. Image file availability.
8. Video file availability.
9. Evaluation label validation.
10. Content format validation.

Result:

```text
10 passed
```

### 25.2 Multimodal Structural Evaluation

Command:

```bash
python -m tests.evaluate_multimodal
```

Validation includes:

- Required response attributes.
- Pydantic schema compatibility.
- Post identifier consistency.
- Valid numerical score ranges.
- Image color percentages.
- Image dimensions.
- Video metadata.
- Keyframe information.

### 25.3 Brand Consistency Evaluation

Command:

```bash
python -m tests.evaluate_brand_consistency
```

Predicted inconsistency classifications are compared with the original synthetic evaluation labels.

The evaluation uses:

- Accuracy.
- Precision.
- Recall.
- F1 score.
- ROC-AUC.
- Confusion matrix.

For binary evaluation, the Inconsistent classification is treated as the positive class.

### 25.4 Similarity Evaluation

Command:

```bash
python -m tests.evaluate_similarity
```

Validates duplicate detection, normalization, unrelated content comparison, self-match exclusion, and semantic embedding integration.

### 25.5 Performance Prediction Evaluation

Command:

```bash
python -m tests.evaluate_performance
```

Validates:

- Model availability.
- Model loading.
- Finite evaluation metrics.
- Chronological data splitting.
- Feature preparation.
- Absence of post-publication input features.
- Valid predictions.
- Supported platform predictions.
- Format comparison.
- Invalid input handling.
- Database persistence.
- Evaluation report consistency.

### 25.6 Recommendation Evaluation

Command:

```bash
python -m tests.evaluate_recommendations
```

Generates and inspects recommendation reports for:

- Hashtag relevance.
- Publishing schedules.
- Content formats.
- Platform strategies.

This is a demonstration evaluation rather than an independent recommendation accuracy benchmark.

### 25.7 Campaign Evaluation

Command:

```bash
python -m tests.evaluate_campaigns
```

Validates:

- Campaign count.
- Historical dataset coverage.
- Required attributes.
- Unique campaign identifiers.
- Unique campaign names.
- Supported platforms.
- Supported formats.
- Captions.
- Hooks.
- Hashtags.
- Video scripts.
- Storyboard structure.
- Brand alignment scores.
- Originality scores.
- Historical reference coverage.
- Duplicate caption detection.
- Similarity thresholds.
- Engagement predictions.
- Publishing recommendations.
- Summary calculations.
- Database persistence.
- Report export.

### 25.8 Compilation Validation

Command:

```bash
python -m compileall -q app.py config.py modules utils pages tests
```

The compilation check completed without reported syntax errors.

### 25.9 Dashboard Verification

The seven dashboard pages were opened and screenshots were captured.

The dashboard verification demonstrates page availability and displayed results.

It does not represent exhaustive automated testing of every interactive control.

---

## 26. Final Evaluation Results

### 26.1 Batch Processing Summary

| Metric | Result |
|---|---:|
| Requested posts | 100 |
| Processed posts | 100 |
| Completed posts | 100 |
| Partial posts | 0 |
| Failed posts | 0 |
| Remaining posts | 0 |
| Quota limited | False |

### 26.2 Multimodal Coverage

| Analysis Type | Completed | Total | Coverage |
|---|---:|---:|---:|
| Text | 100 | 100 | 100% |
| Image | 100 | 100 | 100% |
| Video | 23 | 23 | 100% |
| Overall | 223 | 223 | 100% |

### 26.3 Multimodal Structural Validation

| Metric | Result |
|---|---:|
| Total evaluated | 223 |
| Passed | 223 |
| Failed | 0 |
| Validation pass rate | 100% |

Structural validation confirms response completeness and schema validity, not independent semantic accuracy.

### 26.4 Brand Consistency Improvement

| Metric | Initial | Final |
|---|---:|---:|
| Consistent posts | 57 | 90 |
| Needs improvement | 33 | 0 |
| Inconsistent posts | 10 | 10 |
| Average consistency score | 44.07 | 54.01 |
| Evidence coverage | 81% | 100% |

### 26.5 Classification Evaluation

#### Accuracy

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

#### Precision

```text
Precision = TP / (TP + FP)
```

#### Recall

```text
Recall = TP / (TP + FN)
```

#### F1 Score

```text
F1 = 2 Ã— (Precision Ã— Recall) / (Precision + Recall)
```

### 26.6 Final Classification Metrics

| Metric | Result |
|---|---:|
| Total posts evaluated | 100 |
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1 score | 100% |
| ROC-AUC | 1.00 |

### 26.7 Confusion Matrix

| Actual / Predicted | Consistent | Inconsistent |
|---|---:|---:|
| Consistent | 90 | 0 |
| Inconsistent | 0 | 10 |

| Classification Outcome | Count |
|---|---:|
| True negatives | 90 |
| True positives | 10 |
| False positives | 0 |
| False negatives | 0 |

These results represent synthetic calibration dataset performance.

### 26.8 Functional Test Summary

| Module | Total | Passed | Failed |
|---|---:|---:|---:|
| Core modules | 10 | 10 | 0 |
| Similarity detection | 7 | 7 | 0 |
| Performance prediction | 12 | 12 | 0 |
| Campaign generation | 22 | 22 | 0 |
| Total | 51 | 51 | 0 |

Functional test pass rate: 100%.

### 26.9 Engagement Prediction Results

| Metric | Result |
|---|---:|
| MAE | 1.9391 |
| RMSE | 2.1635 |
| RÂ² | 0.2039 |
| Baseline MAE | 1.8827 |
| Baseline RMSE | 2.4249 |

The model demonstrates modest predictive capability, with improved RMSE but slightly worse MAE compared with the mean baseline.

### 26.10 Campaign Generation Results

| Metric | Result |
|---|---:|
| Generated campaigns | 10 |
| Average brand alignment estimate | 96.30% |
| Average lexical originality | 80.91% |
| Average predicted engagement | 5.97% |
| Successful engagement predictions | 10 |
| Campaigns requiring similarity review | 0 |

### 26.11 Overall Achievement Summary

| Achievement | Result |
|---|---:|
| Historical posts processed | 100/100 |
| Images analyzed | 100/100 |
| Videos analyzed | 23/23 |
| Multimodal analyses validated | 223/223 |
| Brand evidence coverage | 100% |
| Deliberately inconsistent posts identified | 10/10 |
| Functional tests passed | 51/51 |
| Campaign concepts generated | 10/10 |
| Dashboard pages implemented | 7 |
| Dashboard screenshots captured | 7 |

### 26.12 Evaluation Report Files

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

Campaign collection reports are available under:

```text
outputs/campaigns/
```

Functional test results, structural validation, calibration accuracy, and predictive model performance are separate evaluation measures.

They must not be combined into a single overall AI accuracy claim.

---

## 27. Error Handling and Recovery

### 27.1 Dataset Errors

Invalid datasets are identified through:

- Missing required columns.
- Invalid platform values.
- Invalid timestamps.
- Invalid numerical attributes.

### 27.2 AI Response Errors

Gemini responses are processed through JSON parsing and Pydantic schema validation.

Invalid responses are handled as unsuccessful analysis or generation operations.

### 27.3 API Availability Errors

During initial batch processing, temporary Gemini API availability errors occurred.

Example:

```text
503 UNAVAILABLE
```

The first batch produced:

| Metric | Initial Result |
|---|---:|
| Completed posts | 81 |
| Partial posts | 19 |
| Failed posts | 0 |
| Successful analysis operations | 203 |
| Pending analysis operations | 20 |

### 27.4 Recovery Strategy

The batch analysis was executed again without forced regeneration.

```bash
python -m modules.multimodal_analysis --all --delay 5
```

Previously successful analysis results were reused from SQLite.

Only missing analysis operations required new AI requests.

### 27.5 Final Recovery Results

| Metric | Final Result |
|---|---:|
| Completed posts | 100 |
| Partial posts | 0 |
| Failed posts | 0 |
| Successful analysis operations | 223 |
| Pending analysis operations | 0 |

The recovery process successfully achieved complete analysis coverage.

### 27.6 API Quota Handling

The system detects API resource exhaustion errors and can stop batch processing while preserving completed results.

The user can resume processing after quota availability is restored.

### 27.7 Semantic Similarity Fallback

If semantic embedding requests fail, the similarity engine can fall back to lexical similarity.

The result identifies whether semantic comparison was successfully completed.

---

## 28. Security and Responsible AI

### 28.1 API Key Protection

Gemini API credentials are managed using environment variables.

The actual `.env` file must be excluded from GitHub.

### 28.2 Database Security

Parameterized SQLite queries are used to reduce SQL injection risks.

### 28.3 Media Path Validation

Image and video processing modules validate local media paths against supported directories.

This reduces unintended access to unrelated local files.

### 28.4 Media Size Restrictions

Video processing applies a local file size restriction before inline Gemini requests.

### 28.5 Structured Response Validation

Pydantic schemas validate AI-generated response structures.

### 28.6 Prompt Handling

Historical captions and media are treated as input data rather than trusted system instructions.

Prompt-based safeguards and schema validation reduce some risks but do not eliminate prompt injection or incorrect AI responses.

### 28.7 Data Privacy

The demonstration dataset is synthetic.

No real customer records or private social media account credentials are required for the demonstration.

Users should avoid uploading confidential or unauthorized media to external AI services.

### 28.8 Responsible Content Generation

Generated content should be reviewed for:

- Factual accuracy.
- Brand appropriateness.
- Copyright concerns.
- Misleading marketing claims.
- Cultural sensitivity.
- Platform policy compliance.

### 28.9 Model Artifact Security

Serialized pickle model files should only be loaded from trusted sources because unsafe pickle files can execute code during deserialization.

### 28.10 Evaluation Transparency

The project explicitly distinguishes:

- Functional correctness.
- Structural validation.
- Synthetic calibration accuracy.
- AI-estimated brand alignment.
- Heuristic originality.
- Predicted engagement.

No claim of independently verified real-world AI accuracy is made.

---

## 29. System Limitations

1. The demonstration dataset is synthetic.

2. The dataset contains only one demonstration brand.

3. Historical engagement patterns were simulated.

4. Real-world brand datasets have not been independently evaluated.

5. Brand consistency thresholds were calibrated on the evaluation dataset.

6. Structural validation does not establish semantic correctness.

7. Brand alignment scores are generated by an LLM and are subjective estimates.

8. Engagement prediction uses a relatively small dataset.

9. The Random Forest model does not outperform the baseline on every metric.

10. Lexical similarity cannot identify every conceptual duplicate.

11. Semantic comparison is restricted to shortlisted reference content.

12. Campaign originality does not exhaustively compare previous campaign collections.

13. Generated video content consists of scripts and storyboards rather than rendered videos.

14. Carousel posts use representative images instead of complete carousel sequences.

15. Publishing recommendations may rely on small historical sample groups.

16. Historical publishing timezone information is unspecified.

17. AI functionality depends on Gemini availability and API quota.

18. Exact adherence to all arbitrary generation instructions is not guaranteed.

19. Automated social media publishing is not implemented.

20. Dashboard interactions have not undergone exhaustive automated end-to-end testing.

21. Production-scale security and scalability have not been independently benchmarked.

---

## 30. Future Enhancements

The following enhancements can improve the system:

### 30.1 Live Social Media Integration

Integrate official Instagram, Facebook, and LinkedIn APIs for authorized historical and real-time data ingestion.

### 30.2 Automated Scheduling

Enable approved content to be scheduled and published through supported platform APIs.

### 30.3 Advanced Brand Intelligence

Support multiple brands, competitor analysis, and longitudinal brand identity tracking.

### 30.4 Improved Engagement Prediction

Use larger real-world datasets and additional features such as:

- Audience demographics.
- Content topics.
- Historical follower growth.
- Visual embeddings.
- Video characteristics.
- External trends.

### 30.5 Advanced Originality Detection

Compare content using larger semantic reference indexes and cross-campaign similarity analysis.

### 30.6 AI Visual Generation

Generate brand-aligned images and complete carousel assets.

### 30.7 Automated Video Generation

Convert generated scripts and storyboards into rendered short-form videos.

### 30.8 Multilingual Content Generation

Support multiple languages and localized communication strategies.

### 30.9 Independent Evaluation

Evaluate brand consistency and predictive performance using unseen real-world datasets.

### 30.10 Cloud Deployment

Deploy the application using scalable cloud infrastructure with secure credential management.

### 30.11 Multi-User Authentication

Introduce user authentication, role-based permissions, and brand-specific data isolation.

### 30.12 Background Processing

Implement asynchronous task queues, automatic retry policies, and scalable batch processing.

### 30.13 Human Approval Workflow

Introduce human review and approval before publishing generated content.

---

## 31. Requirement and Deliverable Mapping

### 31.1 Core Requirement Mapping

| Requirement | Implementation | Status |
|---|---|---|
| Historical data ingestion | ingestion.py | Implemented |
| Caption and hashtag analysis | text_analysis.py | Implemented |
| Image analysis | image_analysis.py | Implemented |
| Video analysis | video_analysis.py | Implemented |
| Multimodal processing | multimodal_analysis.py | Implemented |
| Brand voice extraction | brand_voice.py | Implemented |
| Brand consistency scoring | brand_consistency.py | Implemented |
| Platform-specific content generation | content_generator.py | Implemented |
| Video scripts and storyboards | content_generator.py | Implemented |
| Duplicate content detection | similarity.py | Implemented |
| Semantic similarity | Gemini embeddings | Implemented |
| Engagement prediction | performance.py | Implemented |
| Hashtag recommendations | recommendations.py | Implemented |
| Publishing recommendations | recommendations.py | Implemented |
| Content format recommendations | recommendations.py | Implemented |
| Ten campaign concepts | campaign_generator.py | Implemented |
| Performance dashboard | Streamlit and Plotly | Implemented |
| Persistent storage | SQLite | Implemented |
| Report export | JSON and CSV | Implemented |
| Technical documentation | This document | Prepared |

### 31.2 Advanced Scenario

The advanced demonstration requires historical content analysis and generation of ten distinct brand-aligned campaign concepts.

| Advanced Requirement | Demonstrated Result |
|---|---|
| Analyze 100 historical posts | 100 posts processed |
| Analyze historical captions | 100 text analyses |
| Analyze historical images | 100 image analyses |
| Analyze available videos | 23 video analyses |
| Identify communication patterns | Brand profile extracted |
| Identify effective content formats | Historical format recommendations |
| Detect inconsistent communication | 10 deliberately inconsistent posts identified |
| Generate ten campaign concepts | 10 concepts generated |
| Evaluate campaign originality | Lexical originality estimates |
| Estimate campaign performance | 10 engagement predictions |
| Provide visual analytics | Seven dashboard pages |

### 31.3 Project Deliverables

- Modular Python source code.
- Synthetic historical dataset.
- Generated historical images.
- Generated historical videos.
- Multimodal analysis engine.
- Brand voice extraction engine.
- Brand consistency evaluation.
- AI content generation platform.
- Similarity and originality detection.
- Random Forest engagement prediction model.
- Intelligent recommendation engine.
- Ten generated campaign concepts.
- Campaign scripts and storyboards.
- SQLite persistence.
- Interactive Streamlit dashboard.
- JSON and CSV evaluation reports.
- Seven dashboard screenshots.
- README documentation.
- Technical documentation.

Repository publication and any required demonstration submission are separate final delivery activities.

---

## 32. Conclusion

Spark Digi AI successfully demonstrates the integration of multimodal artificial intelligence, Natural Language Processing, Computer Vision, Machine Learning, and Data Analytics into a unified social media content and brand intelligence platform.

The system processed 100 historical social media posts and successfully completed 223 multimodal analysis operations, achieving complete text, image, and video analysis coverage.

All 223 analysis results passed structural validation.

The refreshed brand voice profile incorporates complete multimodal evidence. The brand consistency engine classified 90 historical posts as consistent and identified all ten deliberately inconsistent posts in the synthetic calibration dataset.

The platform also provides platform-specific AI content generation, duplicate detection, semantic similarity analysis, engagement prediction, hashtag recommendations, publishing recommendations, and content format recommendations.

The advanced campaign generation module successfully produced ten distinct campaign concepts across Instagram, Facebook, and LinkedIn.

All 51 recorded functional tests passed across the core modules, similarity engine, engagement prediction module, and campaign generation module.

The engagement prediction model demonstrates modest predictive capability, while the campaign evaluation provides useful heuristic estimates of brand alignment and originality.

Although the system has limitations associated with synthetic data, small sample sizes, AI-generated estimates, and calibration-based evaluation, it provides a comprehensive functional demonstration of intelligent social media content generation and brand management.

The modular architecture supports future expansion toward real-world datasets, official social media integrations, advanced predictive models, automated visual generation, and scalable cloud deployment.

---

## 33. References

### Official Technology Documentation

1. Google Gemini API Documentation

   https://ai.google.dev/gemini-api/docs

2. Streamlit Documentation

   https://docs.streamlit.io/

3. Scikit-learn Documentation

   https://scikit-learn.org/stable/

4. Random Forest Regressor Documentation

   https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html

5. OpenCV Documentation

   https://docs.opencv.org/

6. Pandas Documentation

   https://pandas.pydata.org/docs/

7. NumPy Documentation

   https://numpy.org/doc/

8. Pillow Documentation

   https://pillow.readthedocs.io/

9. Plotly Python Documentation

   https://plotly.com/python/

10. SQLite Documentation

    https://www.sqlite.org/docs.html

11. Pydantic Documentation

    https://docs.pydantic.dev/

12. Pytest Documentation

    https://docs.pytest.org/

13. Python Documentation

    https://docs.python.org/3/

14. Git Documentation

    https://git-scm.com/doc

15. GitHub Documentation

    https://docs.github.com/

---

## 34. Developer Information

**Name:** Harini V S

**Department:** Artificial Intelligence and Data Science

**Project:** Multimodal AI Social Media Content & Brand Intelligence Platform

**Organization:** Spark Digi AI

**Role:** AI Application Developer

**GitHub:** https://github.com/harini-3005

### Technical Contributions

- System architecture design.
- Synthetic dataset development.
- Multimodal AI integration.
- Natural Language Processing.
- Computer Vision implementation.
- Brand intelligence development.
- Machine learning model development.
- Similarity analysis.
- AI content generation.
- Campaign generation.
- Database integration.
- Dashboard development.
- Functional testing.
- Evaluation and technical documentation.

---

# END OF TECHNICAL DOCUMENTATION

**Spark Digi AI**

*Transforming Social Media Data into Intelligent Brand Strategies.*
