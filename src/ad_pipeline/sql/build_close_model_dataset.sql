WITH ad_dim AS (
    SELECT
        a.id AS advertising_id,
        a.ad_channel_advertising_id,
        a.ad_channel_project_id,
        a.advertiser_id,
        a.content_id,
        a.optimizer_id,
        a.advertising_name,
        a.budget,
        a.cpa_bid,
        a.create_date_time AS ad_create_time,
        a.status AS ad_status,
        a.ad_channel_status,
        a.ad_channel_first_status,
        a.ad_channel_second_status,
        a.create_source,
        a.is_auto_hosting,
        a.deleted
    FROM public.ad_advertising a
    WHERE a.ad_channel_advertising_id IS NOT NULL
),

close_events AS (
    SELECT
        dim.ad_channel_advertising_id,
        MIN(d.create_date_time) AS close_hour
    FROM public.ad_advertising_close_log_detail d
    JOIN ad_dim dim
      ON d.advertising_id = dim.advertising_id
    WHERE d.status = 2
    GROUP BY 1
),

ad_hour AS (
    SELECT
        s.advertising_id,
        s.ad_channel_advertising_id,
        DATE_TRUNC('hour', s.stat_day::timestamp + (s.stat_hour || ' hour')::interval) AS stat_ts,
        s.stat_day,
        s.stat_hour,
        SUM(COALESCE(s.cost, 0)) AS cost,
        SUM(COALESCE(s.recharge, 0)) AS recharge,
        SUM(COALESCE(s.iaa_amount, 0)) AS iaa_amount,
        SUM(COALESCE(s.h24_amount, 0)) AS h24_amount,
        SUM(COALESCE(s.show_number, 0)) AS show_number,
        SUM(COALESCE(s.click_number, 0)) AS click_number,
        SUM(COALESCE(s.convert_number, 0)) AS convert_number,
        SUM(COALESCE(s.active_number, 0)) AS active_number,
        SUM(COALESCE(s.member_number, 0)) AS member_number,
        SUM(COALESCE(s.recharge_member_number, 0)) AS recharge_member_number,
        SUM(COALESCE(s.repeat_recharge_uv, 0)) AS repeat_recharge_uv,
        MAX(s.ad_channel_type) AS ad_channel_type,
        MAX(s.content_id) AS content_id,
        MAX(s.optimizer_id) AS optimizer_id,
        MAX(s.advertiser_id) AS advertiser_id
    FROM public.ads_advertising_stat_hour s
    WHERE s.stat_day >= '{start_date}'::date
      AND s.stat_day < ('{end_date}'::date + INTERVAL '1 day')
      AND s.ad_channel_advertising_id IS NOT NULL
    GROUP BY 1, 2, 3, 4, 5
),

material_hour AS (
    SELECT
        m.ad_channel_advertising_id,
        DATE_TRUNC('hour', m.stat_day::timestamp + (m.stat_hour || ' hour')::interval) AS stat_ts,
        COUNT(DISTINCT m.ad_channel_material_id) AS material_count,
        SUM(COALESCE(m.total_play_number, 0)) AS total_play_sum,
        SUM(COALESCE(m.valid_play_number, 0)) AS valid_play_sum,
        SUM(COALESCE(m.like_number, 0)) AS like_sum,
        SUM(COALESCE(m.comment_number, 0)) AS comment_sum,
        SUM(COALESCE(m.share_number, 0)) AS share_sum,
        MAX(COALESCE(m.dislike_number, 0)) AS dislike_max,
        MAX(COALESCE(m.report_number, 0)) AS report_max,
        SUM(COALESCE(m.play_percent_25_number, 0))::double precision
            / NULLIF(SUM(COALESCE(m.total_play_number, 0)), 0) AS play_25_rate,
        SUM(COALESCE(m.play_percent_50_number, 0))::double precision
            / NULLIF(SUM(COALESCE(m.total_play_number, 0)), 0) AS play_50_rate,
        SUM(COALESCE(m.play_percent_75_number, 0))::double precision
            / NULLIF(SUM(COALESCE(m.total_play_number, 0)), 0) AS play_75_rate,
        SUM(COALESCE(m.play_percent_99_number, 0))::double precision
            / NULLIF(SUM(COALESCE(m.total_play_number, 0)), 0) AS play_99_rate,
        SUM(COALESCE(m.valid_play_number, 0))::double precision
            / NULLIF(SUM(COALESCE(m.total_play_number, 0)), 0) AS valid_play_rate,
        MIN(m.material_crate_date_time) AS first_material_create_time
    FROM public.ads_material_stat_hour m
    WHERE m.stat_day >= '{start_date}'::date
      AND m.stat_day < ('{end_date}'::date + INTERVAL '1 day')
      AND m.ad_channel_advertising_id IS NOT NULL
    GROUP BY 1, 2
),

base AS (
    SELECT
        h.ad_channel_advertising_id,
        h.stat_day,
        h.stat_hour,
        h.stat_ts,
        h.cost,
        h.recharge,
        h.iaa_amount,
        h.h24_amount,
        h.show_number,
        h.click_number,
        h.convert_number,
        h.active_number,
        h.member_number,
        h.recharge_member_number,
        h.repeat_recharge_uv,
        CASE
            WHEN h.cost > 0 THEN (COALESCE(h.recharge, 0) + COALESCE(h.iaa_amount, 0))::double precision / h.cost
            ELSE NULL
        END AS roi,
        CASE
            WHEN h.show_number > 0 THEN h.click_number::double precision / h.show_number
            ELSE NULL
        END AS ctr,
        CASE
            WHEN h.click_number > 0 THEN h.convert_number::double precision / h.click_number
            ELSE NULL
        END AS cvr,
        CASE
            WHEN COALESCE(h.recharge, 0) + COALESCE(h.iaa_amount, 0) > 0
                THEN COALESCE(h.iaa_amount, 0)::double precision / (COALESCE(h.recharge, 0) + COALESCE(h.iaa_amount, 0))
            ELSE NULL
        END AS iaa_ratio,
        COALESCE(h.recharge, 0) + COALESCE(h.iaa_amount, 0) AS total_revenue,
        COALESCE(m.total_play_sum, 0) AS total_play_sum,
        COALESCE(m.valid_play_sum, 0) AS valid_play_sum,
        COALESCE(m.like_sum, 0) AS like_sum,
        COALESCE(m.comment_sum, 0) AS comment_sum,
        COALESCE(m.share_sum, 0) AS share_sum,
        COALESCE(m.dislike_max, 0) AS dislike_max,
        COALESCE(m.report_max, 0) AS report_max,
        m.play_25_rate,
        m.play_50_rate,
        m.play_75_rate,
        m.play_99_rate,
        m.valid_play_rate,
        COALESCE(m.material_count, 0) AS material_count,
        COALESCE(h.ad_channel_type, 0) AS ad_channel_type,
        COALESCE(dim.content_id, h.content_id, 0) AS content_id,
        COALESCE(dim.optimizer_id, h.optimizer_id) AS optimizer_id,
        dim.advertising_id,
        COALESCE(dim.advertiser_id, h.advertiser_id) AS advertiser_id,
        dim.ad_channel_project_id,
        dim.advertising_name,
        dim.budget,
        dim.cpa_bid,
        dim.ad_create_time,
        dim.ad_status,
        dim.ad_channel_status,
        dim.ad_channel_first_status,
        dim.ad_channel_second_status,
        dim.create_source,
        dim.is_auto_hosting,
        close.close_hour
    FROM ad_hour h
    LEFT JOIN material_hour m
        ON h.ad_channel_advertising_id = m.ad_channel_advertising_id
       AND h.stat_ts = m.stat_ts
    LEFT JOIN ad_dim dim
        ON h.ad_channel_advertising_id = dim.ad_channel_advertising_id
    LEFT JOIN close_events close
        ON h.ad_channel_advertising_id = close.ad_channel_advertising_id
),

windowed AS (
    SELECT
        b.*,
        AVG(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING
        ) AS roi_r1h_mean,
        AVG(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
        ) AS roi_r3h_mean,
        AVG(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS roi_r6h_mean,
        AVG(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
        ) AS roi_r12h_mean,
        AVG(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS roi_r24h_mean,
        STDDEV_SAMP(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS roi_r6h_std,
        STDDEV_SAMP(roi) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS roi_r24h_std,
        AVG(ctr) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS ctr_r6h_mean,
        AVG(ctr) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS ctr_r24h_mean,
        STDDEV_SAMP(ctr) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS ctr_r6h_std,
        AVG(cost) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS cost_r6h_mean,
        AVG(cost) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS cost_r24h_mean,
        STDDEV_SAMP(cost) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS cost_r24h_std,
        AVG(recharge) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS recharge_r6h_mean,
        AVG(recharge) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS recharge_r24h_mean,
        AVG(total_revenue) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS total_revenue_r6h_mean,
        AVG(total_revenue) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS total_revenue_r24h_mean,
        STDDEV_SAMP(total_revenue) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS total_revenue_r24h_std,
        AVG(play_99_rate) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS play99_r6h_mean,
        AVG(play_99_rate) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS play99_r24h_mean,
        AVG(valid_play_rate) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS valid_play_r6h_mean,
        AVG(valid_play_rate) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS valid_play_r24h_mean,
        AVG(report_max) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS report_r6h_mean,
        AVG(report_max) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS report_r24h_mean,
        AVG(iaa_ratio) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS iaa_ratio_r6h_mean,
        AVG(iaa_ratio) OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS iaa_ratio_r24h_mean,
        ROW_NUMBER() OVER(
            PARTITION BY ad_channel_advertising_id
            ORDER BY stat_ts
        ) - 1 AS hours_since_start
    FROM base b
),

labeled AS (
    SELECT
        w.*,
        EXTRACT(HOUR FROM w.stat_ts) AS hour_of_day,
        EXTRACT(DOW FROM w.stat_ts) AS day_of_week,
        CASE WHEN EXTRACT(DOW FROM w.stat_ts) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
        CASE
            WHEN w.close_hour IS NOT NULL
             AND w.stat_ts >= DATE_TRUNC('hour', w.close_hour) - INTERVAL '4 hour'
             AND w.stat_ts < DATE_TRUNC('hour', w.close_hour)
                THEN 1
            ELSE 0
        END AS label
    FROM windowed w
)

SELECT *
FROM labeled
WHERE close_hour IS NULL OR stat_ts < DATE_TRUNC('hour', close_hour)
ORDER BY ad_channel_advertising_id, stat_ts;
