"""Road vehicle stock of the five segments: Eurostat backbone and plausibility flags (MULTIYEAR_PLAN.md §6.12)."""


rule prepare_road_stock:
    input:
        road_eqs_lorroa="<resources>/automatic/eurostat/raw/road_eqs_lorroa.csv",
        road_eqs_carmot="<resources>/automatic/eurostat/raw/road_eqs_carmot.csv",
        road_eqs_busveh="<resources>/automatic/eurostat/raw/road_eqs_busveh.csv",
        road_eqs_mopeds="<resources>/automatic/eurostat/raw/road_eqs_mopeds.csv",
        population=f"{HD_DIR}/eurostat/demo_pjan.csv",
        levels=rules.fill_heavy_duty_levels.output.levels,
        vkm=rules.combine_national_road_vkm.output.vkm,
        jrc=rules.combine_jrc_idees_road_stock.output.stock,
        module=rules.fill_national_road_stock.output.stock,
        detail=rules.prepare_eurostat_road_stock.output.detail,
    output:
        stock="<resources>/automatic/road_stock/stock.parquet",
        flags="<resources>/automatic/road_stock/stock_flags.csv",
    log:
        "<logs>/prepare_road_stock.log",
    conda:
        "../envs/module.yaml"
    params:
        codes=HD["country_codes"],
        countries=lambda wc: hd_countries(),
        years=module_years(),
        checks=internal["road_stock"]["checks"],
    message:
        "Road vehicle stock of the five segments per country and year from Eurostat, with plausibility flags."
    script:
        "../scripts/prepare_road_stock.py"
