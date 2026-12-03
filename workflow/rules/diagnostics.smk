"""Diagnostic plots. Not part of the module interface: built only when requested."""


rule plot_heavy_duty_split:
    input:
        levels=rules.fill_heavy_duty_levels.output.levels,
    output:
        figure="<resources>/automatic/diagnostics/heavy_duty_split.png",
    log:
        "<logs>/plot_heavy_duty_split.log",
    conda:
        "../envs/module.yaml"
    params:
        reference_year=config["heavy_duty"]["reference_year"],
    message:
        "Plot heavy-duty vehicle-km per country and year by component, after gap filling."
    script:
        "../scripts/plot_heavy_duty_split.py"


def road_network_inputs():
    """Road graph and routed / walked truck-km of every country (allocation.network: osm)."""
    return {
        f"{kind}_{c}": f"{SPATIAL_DIR}/roads/{c}_{suffix}.parquet"
        for c in hd_countries()
        for kind, suffix in [
            ("edges", "edges"),
            ("long", "long_haul_vkm"),
            ("short", "short_haul_vkm"),
        ]
    }


rule plot_heavy_duty_allocation:
    input:
        **spatial_inputs(),
        **allocation_keys(),
        **road_network_inputs(),
        levels=rules.fill_heavy_duty_levels.output.levels,
        segments=rules.split_etisplus_country_segments.output.segments,
        regions=f"{HD_DIR}/etisplus/regions.csv",
        vkm_international=rules.allocate_heavy_duty_vkm.output.international,
        vkm_domestic_long=rules.allocate_heavy_duty_vkm.output.domestic_long,
        vkm_domestic_short=rules.allocate_heavy_duty_vkm.output.domestic_short,
        annual=rules.aggregate_heavy_duty_vkm.output.vkm,
        shapes="<user_shapes>",
    output:
        figure="<resources>/automatic/diagnostics/heavy_duty_allocation_{shapes}_{year}.png",
        zoom="<resources>/automatic/diagnostics/heavy_duty_allocation_zoom_{shapes}_{year}.png",
    log:
        "<logs>/{shapes}/plot_heavy_duty_allocation_{year}.log",
    wildcard_constraints:
        year=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        codes=HD["country_codes"],
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
        countries=hd_countries(),
        epochs=short_haul_epochs(),
        versions=HD["spatial"]["nuts3"]["versions"],
        network=allocation_network(),
    message:
        "Summary figure of the heavy-duty allocation in {wildcards.year}: levels, road network, keys, results per '{wildcards.shapes}' shape."
    script:
        "../scripts/plot_heavy_duty_allocation.py"


rule validate_heavy_duty_counts:
    input:
        counts="<user_counts>",
        road_vkm="<user_road_vkm>",
        edges=f"{SPATIAL_DIR}/roads/{{country}}_edges.parquet",
        long=f"{SPATIAL_DIR}/roads/{{country}}_long_haul_vkm.parquet",
        short=f"{SPATIAL_DIR}/roads/{{country}}_short_haul_vkm.parquet",
        levels=rules.fill_heavy_duty_levels.output.levels,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        figure="<resources>/automatic/diagnostics/heavy_duty_counts_{country}_{year}.png",
        metrics="<resources>/automatic/diagnostics/heavy_duty_counts_{country}_{year}.csv",
    log:
        "<logs>/validate_heavy_duty_counts_{country}_{year}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
        year=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
    message:
        "Heavy-duty trucks on the roads of {wildcards.country} in {wildcards.year} vs user-provided traffic counts."
    script:
        "../scripts/validate_heavy_duty_counts.py"


rule validate_heavy_duty_scales:
    input:
        **{
            f"nuts_{v}": f"{SPATIAL_DIR}/nuts3_{v}.tif"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        counts="<user_counts>",
        road_vkm="<user_road_vkm>",
        link_vkm="<user_link_vkm>",
        edges=f"{SPATIAL_DIR}/roads/{{country}}_edges.parquet",
        long=f"{SPATIAL_DIR}/roads/{{country}}_long_haul_vkm.parquet",
        short=f"{SPATIAL_DIR}/roads/{{country}}_short_haul_vkm.parquet",
        levels=rules.fill_heavy_duty_levels.output.levels,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        nuts_codes=rules.prepare_heavy_duty_nuts3.output.codes,
    output:
        figure="<resources>/automatic/diagnostics/heavy_duty_scales_{country}_{year}.png",
        metrics="<resources>/automatic/diagnostics/heavy_duty_scales_{country}_{year}.csv",
    log:
        "<logs>/validate_heavy_duty_scales_{country}_{year}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
        year=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
        versions=HD["spatial"]["nuts3"]["versions"],
    message:
        "Scale of reliability of the heavy-duty road allocation in {wildcards.country}, {wildcards.year}: counts summed over corridors and regions."
    script:
        "../scripts/validate_heavy_duty_scales.py"


rule validate_heavy_duty_shares:
    input:
        **{
            f"nuts_{v}": f"{SPATIAL_DIR}/nuts3_{v}.tif"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        **{
            f"population_{e}": f"{SPATIAL_DIR}/population_{e}.tif"
            for e in HD["spatial"]["ghs_pop"]["epochs"]
        },
        counts="<user_counts>",
        road_vkm="<user_road_vkm>",
        link_vkm="<user_link_vkm>",
        region_vkm="<user_region_vkm>",
        gdp="<user_gdp>",
        gdp_eurostat=f"{HD_DIR}/eurostat/nama_10r_3gdp.csv",
        edges=f"{SPATIAL_DIR}/roads/{{country}}_edges.parquet",
        long=f"{SPATIAL_DIR}/roads/{{country}}_long_haul_vkm.parquet",
        short=f"{SPATIAL_DIR}/roads/{{country}}_short_haul_vkm.parquet",
        levels=rules.fill_heavy_duty_levels.output.levels,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        nuts_codes=rules.prepare_heavy_duty_nuts3.output.codes,
    output:
        figure="<resources>/automatic/diagnostics/heavy_duty_shares_{country}_{year}.png",
        metrics="<resources>/automatic/diagnostics/heavy_duty_shares_{country}_{year}.csv",
    log:
        "<logs>/validate_heavy_duty_shares_{country}_{year}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
        year=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
        versions=HD["spatial"]["nuts3"]["versions"],
        epochs=HD["spatial"]["ghs_pop"]["epochs"],
    message:
        "Distribution of heavy-duty vkm over regions in {wildcards.country}, {wildcards.year}: road allocation vs road length, population and GDP."
    script:
        "../scripts/validate_heavy_duty_shares.py"


rule plot_road_stock:
    input:
        stock=rules.prepare_road_stock.output.stock,
    output:
        figure="<resources>/automatic/diagnostics/road_stock_{category}.png",
    log:
        "<logs>/plot_road_stock_{category}.log",
    wildcard_constraints:
        category="heavy_duty|light_duty|passenger_car|bus|motorcycle",
    conda:
        "../envs/module.yaml"
    params:
        reference_year=config["heavy_duty"]["reference_year"],
    message:
        "Plot the {wildcards.category} vehicle stock per country and year, with the plausibility flags."
    script:
        "../scripts/plot_road_stock.py"


rule plot_road_stock_filled:
    input:
        stock=rules.prepare_road_stock.output.stock,
    output:
        figure="<resources>/automatic/diagnostics/road_stock_filled_{category}.png",
    log:
        "<logs>/plot_road_stock_filled_{category}.log",
    wildcard_constraints:
        category="heavy_duty|light_duty|passenger_car|bus|motorcycle",
    conda:
        "../envs/module.yaml"
    params:
        reference_year=config["heavy_duty"]["reference_year"],
    message:
        "Plot the {wildcards.category} module vehicle stock per country and year, coloured by how each value was obtained."
    script:
        "../scripts/plot_road_stock_filled.py"


rule plot_light_duty_ratio:
    input:
        stock=rules.prepare_road_stock.output.stock,
    output:
        figure="<resources>/automatic/diagnostics/light_duty_per_car.png",
    log:
        "<logs>/plot_light_duty_ratio.log",
    conda:
        "../envs/module.yaml"
    params:
        reference_year=config["heavy_duty"]["reference_year"],
    message:
        "Plot light duty vehicles per passenger car per country and year, against the range of the countries with reported data."
    script:
        "../scripts/plot_light_duty_ratio.py"
