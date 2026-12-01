# Data Sources - All Human-Generated

## Primary Sources

### 1. Jehovah's Witness Publications (JW.org)
- **Source**: Official publications from jw.org
- **Languages**: Twi (aka), English (en), Chinese (zh)
- **Content**: Magazines (Watchtower, Awake!), books, brochures, daily texts
- **Format**: Parallel paragraphs/sentences aligned across languages
- **License**: CC-BY-NC-4.0 (JW.org terms allow non-commercial reuse with attribution)
- **Collection**: Automated via JW.org API and web scraping (jw_pipeline.py, jw_cli.py)

### 2. Bible Translations
- **Sources**: Multiple Bible versions in Twi, English, Chinese
- **Languages**: Twi (multiple versions), English (KJV, NIV, etc.), Chinese (CUV, etc.)
- **Content**: Full Bible text with verse alignment
- **License**: Public domain / CC-BY-NC-4.0 depending on version
- **Collection**: Existing aligned Bible corpora + verse alignment

## Data Processing Pipeline
1. **Extraction**: JW.org API + Bible verse databases
2. **Alignment**: Sentence/paragraph level alignment across languages
3. **Cleaning**: Deduplication, length filtering, quality filtering
4. **Bracketing**: Angle-bracket marking of shared terminology (translation control)
4. **Multiscale**: Verse/sentence → paragraph → article grouping
5. **Coverage Selection**: Near-minimal word-coverage subset per language/direction
5. **Train/Val Split**: 80/20 per direction with coverage preservation

## Statistics (Twi Subset)
| Split | Examples | Directions |
|-------|----------|------------|
| Train | 615,094 | twi2en, en2twi, zh2twi, twi2zh |
| Val   | 122,289 | twi2en, en2twi, zh2twi, twi2zh |

## Human-Only Guarantee
- **No synthetic data**: All parallel text is human-translated
- **No back-translation**: No MT-generated data in training
- **No LLM-generated**: No synthetic parallel data from LLMs
- **Source verification**: All data traceable to JW.org publications or Bible versions

## License
- **Data**: CC-BY-NC-4.0 (respecting JW.org and Bible publisher terms)
- **Code**: MIT License
