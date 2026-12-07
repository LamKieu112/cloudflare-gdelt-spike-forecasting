WITH filtered_events AS (
  SELECT
    -- Convert ingestion timestamp (DATEADDED) to YYYY-MM-DD to prevent look-ahead leakage
    PARSE_DATE('%Y%m%d', SUBSTR(CAST(DATEADDED AS STRING), 1, 8)) AS arrival_date,

    -- Map target countries (FIPS 2-letter / ISO 3-letter codes) and regional spillover groups
    CASE
      WHEN ActionGeo_CountryCode = 'UP' OR Actor1CountryCode = 'UKR' OR Actor2CountryCode = 'UKR' THEN 'UKR'
      WHEN ActionGeo_CountryCode = 'IS' OR Actor1CountryCode = 'ISR' OR Actor2CountryCode = 'ISR' THEN 'ISR'
      WHEN ActionGeo_CountryCode = 'GM' OR Actor1CountryCode = 'DEU' OR Actor2CountryCode = 'DEU' THEN 'DEU'
      -- Eastern Europe regional context (FIPS 'BO' = Belarus; erroneous 'BY' excluded)
      WHEN ActionGeo_CountryCode IN ('RS', 'BO', 'PL', 'RO', 'MD', 'LG', 'LH', 'EN') THEN 'REG_EEU'
      -- Middle East regional context
      WHEN ActionGeo_CountryCode IN ('GZ', 'WE', 'LE', 'SY', 'JO', 'EG', 'IR', 'YM') THEN 'REG_MEA'
      ELSE 'OTHER'
    END AS target_group,

    -- CAMEO event classification & tone metrics
    QuadClass,
    EventRootCode,
    GoldsteinScale,
    AvgTone
  FROM `gdelt-bq.gdeltv2.events`
  WHERE
    -- Filter study window by system ingestion time (Oct 2021 – Dec 2025)
    DATEADDED >= 20211001000000
    AND DATEADDED <= 20251231235959
)

SELECT
  arrival_date,
  target_group,
  COUNT(*) AS total_events,
  -- Verbal conflict (QuadClass = 3) and material conflict (QuadClass = 4) counts
  COUNTIF(QuadClass = 3) AS verbal_conflict_count,
  COUNTIF(QuadClass = 4) AS material_conflict_count,
  -- Protest / riot events (CAMEO RootCode = '14')
  COUNTIF(EventRootCode = '14') AS protest_count,
  -- Normalized conflict share
  SAFE_DIVIDE(COUNTIF(QuadClass IN (3, 4)), COUNT(*)) AS conflict_share,
  AVG(GoldsteinScale) AS avg_goldstein,
  AVG(AvgTone) AS avg_tone
FROM filtered_events
WHERE target_group != 'OTHER'
GROUP BY arrival_date, target_group
ORDER BY arrival_date ASC, target_group ASC;
