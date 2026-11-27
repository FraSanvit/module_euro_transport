"""Heavy-duty vehicle-km: spatial allocation (MULTIYEAR_PLAN.md §6.1-§6.2, §6.10)."""

SPATIAL_DIR = f"{HD_DIR}/spatial"


rule download_heavy_duty_spatial_countries:
    output:
        countries=f"{SPATIAL_DIR}/raw/countries_03m.geojson",
    log:
        "<logs>/download_heavy_duty_spatial_countries.log",
    conda:
        "../envs/module.yaml"
    params:
        url=HD["spatial"]["countries"],
    message:
        "Download GISCO country polygons (1:3 million) for the allocation grid."
    shell:
        'curl -sSfL --retry 5 --retry-delay 10 -o {output.countries} "{params.url}" 2> {log}'


rule download_heavy_duty_spatial_carved:
    output:
        shape=f"{SPATIAL_DIR}/raw/carved_{{country}}.geojson",
    log:
        "<logs>/download_heavy_duty_spatial_carved_{country}.log",
    conda:
        "../envs/module.yaml"
    params:
        url=lambda wc: HD["spatial"]["carved"][wc.country]["url"],
    message:
        "Download the polygon of {wildcards.country}, which GISCO does not separate."
    shell:
        'curl -sSfL --retry 5 --retry-delay 10 -o {output.shape} "{params.url}" 2> {log}'


def carved_inputs(wildcards):
    """Polygons of processed countries GISCO does not separate (e.g. Kosovo)."""
    return {
        iso: f"{SPATIAL_DIR}/raw/carved_{iso}.geojson"
        for iso in HD["spatial"]["carved"]
        if iso in hd_countries()
    }


rule prepare_heavy_duty_grid:
    input:
        unpack(carved_inputs),
        countries=rules.download_heavy_duty_spatial_countries.output.countries,
    output:
        raster=f"{SPATIAL_DIR}/grid_countries.tif",
        polygons=f"{SPATIAL_DIR}/grid_countries.parquet",
    log:
        "<logs>/prepare_heavy_duty_grid.log",
    conda:
        "../envs/module.yaml"
    params:
        codes=HD["country_codes"],
        scope=lambda wc: hd_countries(),
        crs=HD["crs"],
        resolution=config["heavy_duty"]["grid"]["resolution_m"],
        bbox_lonlat=HD["spatial"]["bbox_lonlat"],
        buffer_km=HD["spatial"]["buffer_km"],
        carved=HD["spatial"]["carved"],
    message:
        "Allocation grid and country raster (cell centre in the country polygon)."
    script:
        "../scripts/prepare_heavy_duty_grid.py"


rule download_heavy_duty_ghs_pop:
    output:
        zip=f"{SPATIAL_DIR}/raw/ghs_pop_{{epoch}}.zip",
    log:
        "<logs>/download_heavy_duty_ghs_pop_{epoch}.log",
    wildcard_constraints:
        epoch=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        url=lambda wc: HD["spatial"]["ghs_pop"]["url"].format(epoch=wc.epoch),
    message:
        "Download GHS-POP R2023A population, epoch {wildcards.epoch} (1 km, about 320 MB)."
    shell:
        'curl -sSfL --retry 5 --retry-delay 10 -o {output.zip} "{params.url}" 2> {log}'


rule download_heavy_duty_ghs_nres:
    output:
        zip=f"{SPATIAL_DIR}/raw/ghs_built_nres_{{epoch}}.zip",
    log:
        "<logs>/download_heavy_duty_ghs_nres_{epoch}.log",
    wildcard_constraints:
        epoch=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        url=lambda wc: HD["spatial"]["ghs_built_nres"]["url"].format(epoch=wc.epoch),
    message:
        "Download GHSL non-residential built-up surface, epoch {wildcards.epoch} (1 km, about 34 MB)."
    shell:
        'curl -sSfL --retry 5 --retry-delay 10 -o {output.zip} "{params.url}" 2> {log}'


rule prepare_heavy_duty_nres:
    input:
        zip=rules.download_heavy_duty_ghs_nres.output.zip,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        population=f"{SPATIAL_DIR}/non_residential_built_{{epoch}}.tif",
    log:
        "<logs>/prepare_heavy_duty_nres_{epoch}.log",
    wildcard_constraints:
        epoch=r"\d{4}",
    conda:
        "../envs/module.yaml"
    message:
        "Non-residential built-up surface on the allocation grid, epoch {wildcards.epoch}."
    script:
        "../scripts/prepare_heavy_duty_population.py"


def short_haul_weights():
    """Within-region weight rasters of the short-haul key, by epoch (config short_haul.weight)."""
    weight = config["heavy_duty"]["short_haul"]["weight"]
    block, prefix = {
        "population": ("ghs_pop", "population"),
        "non_residential_built": ("ghs_built_nres", "non_residential_built"),
    }[weight]
    return {
        f"weight_{e}": f"{SPATIAL_DIR}/{prefix}_{e}.tif"
        for e in HD["spatial"][block]["epochs"]
    }


def short_haul_epochs():
    weight = config["heavy_duty"]["short_haul"]["weight"]
    block = {"population": "ghs_pop", "non_residential_built": "ghs_built_nres"}[weight]
    return HD["spatial"][block]["epochs"]


rule prepare_heavy_duty_population:
    input:
        zip=rules.download_heavy_duty_ghs_pop.output.zip,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        population=f"{SPATIAL_DIR}/population_{{epoch}}.tif",
    log:
        "<logs>/prepare_heavy_duty_population_{epoch}.log",
    wildcard_constraints:
        epoch=r"\d{4}",
    conda:
        "../envs/module.yaml"
    message:
        "Population on the allocation grid, GHS-POP epoch {wildcards.epoch}."
    script:
        "../scripts/prepare_heavy_duty_population.py"


rule download_heavy_duty_nuts3:
    output:
        nuts=f"{SPATIAL_DIR}/raw/nuts3_{{version}}.geojson",
    log:
        "<logs>/download_heavy_duty_nuts3_{version}.log",
    wildcard_constraints:
        version=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        url=lambda wc: HD["spatial"]["nuts3"]["url"].format(version=wc.version),
    message:
        "Download GISCO NUTS-3 polygons, version {wildcards.version}."
    shell:
        'curl -sSfL --retry 5 --retry-delay 10 -o {output.nuts} "{params.url}" 2> {log}'


rule prepare_heavy_duty_nuts3:
    input:
        **{
            f"nuts_{v}": f"{SPATIAL_DIR}/raw/nuts3_{v}.geojson"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        grid=rules.prepare_heavy_duty_grid.output.raster,
        loaded=f"{HD_DIR}/eurostat/road_go_na_rl3g.csv",
        unloaded=f"{HD_DIR}/eurostat/road_go_na_ru3g.csv",
    output:
        **{
            f"raster_{v}": f"{SPATIAL_DIR}/nuts3_{v}.tif"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        codes=f"{SPATIAL_DIR}/nuts3_codes.parquet",
        tonnes=f"{SPATIAL_DIR}/nuts3_tonnes.parquet",
    log:
        "<logs>/prepare_heavy_duty_nuts3.log",
    conda:
        "../envs/module.yaml"
    params:
        versions=HD["spatial"]["nuts3"]["versions"],
    message:
        "NUTS-3 regions on the allocation grid and NUTS-3 tonnes loaded and unloaded."
    script:
        "../scripts/prepare_heavy_duty_nuts3.py"


rule prepare_heavy_duty_etisplus_keys:
    input:
        **short_haul_weights(),
        **{
            f"nuts_{v}": f"{SPATIAL_DIR}/nuts3_{v}.tif"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        edges=rules.split_etisplus_od_flows.output.edges,
        legs=rules.split_etisplus_od_flows.output.legs,
        nodes=f"{HD_DIR}/etisplus/nodes.csv",
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
        nuts_codes=rules.prepare_heavy_duty_nuts3.output.codes,
        tonnes=rules.prepare_heavy_duty_nuts3.output.tonnes,
    output:
        network_dom=f"{SPATIAL_DIR}/etisplus_network_dom.tif",
        network_int=f"{SPATIAL_DIR}/etisplus_network_int.tif",
        legs_dom=f"{SPATIAL_DIR}/etisplus_legs_dom.tif",
        legs_int=f"{SPATIAL_DIR}/etisplus_legs_int.tif",
    log:
        "<logs>/prepare_heavy_duty_etisplus_keys.log",
    conda:
        "../envs/module.yaml"
    params:
        epochs=short_haul_epochs(),
        versions=HD["spatial"]["nuts3"]["versions"],
        codes=HD["country_codes"],
        reference_year=config["heavy_duty"]["reference_year"],
        ferry_sea_share=HD["etisplus"]["ferry_sea_share"],
    message:
        "ETISplus keys on the grid: E-road vkm and first/last legs, domestic and international."
    script:
        "../scripts/prepare_heavy_duty_etisplus_keys.py"


def spatial_inputs():
    """Inputs shared by the allocation of every year."""
    return {
        **short_haul_weights(),
        **{
            f"nuts_{v}": f"{SPATIAL_DIR}/nuts3_{v}.tif"
            for v in HD["spatial"]["nuts3"]["versions"]
        },
        "grid": rules.prepare_heavy_duty_grid.output.raster,
        "polygons": rules.prepare_heavy_duty_grid.output.polygons,
        "nuts_codes": rules.prepare_heavy_duty_nuts3.output.codes,
        "tonnes": rules.prepare_heavy_duty_nuts3.output.tonnes,
    }


def allocation_network():
    return config["heavy_duty"]["allocation"]["network"]


def allocation_keys():
    """Key rasters of the allocation: ETISplus (E-roads + legs) or the road keys."""
    if allocation_network() == "osm":
        return {
            "road_long_dom": f"{SPATIAL_DIR}/road_long_dom.tif",
            "road_long_int": f"{SPATIAL_DIR}/road_long_int.tif",
            "road_short": f"{SPATIAL_DIR}/road_short.tif",
        }
    return {
        k: f"{SPATIAL_DIR}/etisplus_{k}.tif"
        for k in ["network_dom", "network_int", "legs_dom", "legs_int"]
    }


rule prepare_heavy_duty_road_keys:
    input:
        **{
            f"edges_{c}": f"{SPATIAL_DIR}/roads/{c}_edges.parquet"
            for c in hd_countries()
        },
        **{
            f"long_{c}": f"{SPATIAL_DIR}/roads/{c}_long_haul_vkm.parquet"
            for c in hd_countries()
        },
        **{
            f"short_{c}": f"{SPATIAL_DIR}/roads/{c}_short_haul_vkm.parquet"
            for c in hd_countries()
        },
        grid=rules.prepare_heavy_duty_grid.output.raster,
    output:
        long_dom=f"{SPATIAL_DIR}/road_long_dom.tif",
        long_int=f"{SPATIAL_DIR}/road_long_int.tif",
        short=f"{SPATIAL_DIR}/road_short.tif",
    log:
        "<logs>/prepare_heavy_duty_road_keys.log",
    conda:
        "../envs/module.yaml"
    params:
        countries=hd_countries(),
    message:
        "Road keys on the grid: routed long-haul / international and walked short-haul truck-km."
    script:
        "../scripts/prepare_heavy_duty_road_keys.py"


rule allocate_heavy_duty_vkm:
    input:
        **spatial_inputs(),
        **allocation_keys(),
        levels=rules.fill_heavy_duty_levels.output.levels,
    output:
        international="<results>/heavy_duty/{year}/vkm_international.tif",
        domestic_long="<results>/heavy_duty/{year}/vkm_domestic_long.tif",
        domestic_short="<results>/heavy_duty/{year}/vkm_domestic_short.tif",
        report="<results>/heavy_duty/{year}/allocation_report.parquet",
    log:
        "<logs>/allocate_heavy_duty_vkm_{year}.log",
    wildcard_constraints:
        year=r"\d{4}",
    conda:
        "../envs/module.yaml"
    params:
        epochs=short_haul_epochs(),
        versions=HD["spatial"]["nuts3"]["versions"],
        codes=HD["country_codes"],
        network=allocation_network(),
        key_names=list(allocation_keys()),
    message:
        "Heavy-duty vkm rasters for {wildcards.year}: national levels spread over their keys."
    script:
        "../scripts/allocate_heavy_duty_vkm.py"


rule aggregate_heavy_duty_vkm:
    input:
        **{
            f"{c}_{y}": f"<results>/heavy_duty/{y}/vkm_{c}.tif"
            for y in hd_years()
            for c in ["international", "domestic_long", "domestic_short"]
        },
        shapes="<user_shapes>",
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        vkm="<results>/{shapes}/heavy_duty/annual_vkm.parquet",
        diagnostics="<results>/{shapes}/heavy_duty/diagnostics.parquet",
    log:
        "<logs>/{shapes}/aggregate_heavy_duty_vkm.log",
    conda:
        "../envs/module.yaml"
    params:
        years=hd_years(),
    message:
        "Heavy-duty vkm per shape of '{wildcards.shapes}', year and component."
    script:
        "../scripts/aggregate_heavy_duty_vkm.py"


rule download_heavy_duty_osm:
    output:
        pbf=temp(f"{SPATIAL_DIR}/raw/osm/{{country}}.osm.pbf"),
    log:
        "<logs>/download_heavy_duty_osm_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        url=lambda wc: HD["spatial"]["osm"]["url"].format(
            region=HD["spatial"]["osm"]["regions"][wc.country]
        ),
    message:
        "Download the Geofabrik OSM extract of {wildcards.country} (up to ~4 GB)."
    shell:
        'curl -sSfL --retry 5 --retry-all-errors --retry-delay 10 -o {output.pbf} "{params.url}" 2> {log}'


def osm_highway_filter():
    """osmium tags-filter expression for the configured road classes and their links."""
    classes = config["heavy_duty"]["short_haul"]["network"]["classes"]
    values = [v for c in classes for v in (c, f"{c}_link")]
    return "w/highway=" + ",".join(values)


rule filter_heavy_duty_osm:
    input:
        pbf=rules.download_heavy_duty_osm.output.pbf,
    output:
        pbf=f"{SPATIAL_DIR}/raw/osm/{{country}}_roads.osm.pbf",
    log:
        "<logs>/filter_heavy_duty_osm_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        expression=osm_highway_filter(),
    message:
        "Keep the road classes of the network in the OSM extract of {wildcards.country}."
    shell:
        "osmium tags-filter --overwrite -o {output.pbf} {input.pbf} {params.expression} 2> {log}"


rule prepare_heavy_duty_road_graph:
    input:
        pbf=rules.filter_heavy_duty_osm.output.pbf,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        edges=f"{SPATIAL_DIR}/roads/{{country}}_edges.parquet",
        nodes=f"{SPATIAL_DIR}/roads/{{country}}_nodes.parquet",
    log:
        "<logs>/prepare_heavy_duty_road_graph_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
        min_component_km=HD["spatial"]["osm"]["min_component_km"],
        sea_fill_km=HD["spatial"]["osm"]["sea_fill_km"],
    message:
        "Road graph of {wildcards.country}: OSM ways split at junctions, edges inside the country."
    script:
        "../scripts/prepare_heavy_duty_road_graph.py"


def road_neighbours(country):
    """Land neighbours of a country that are in the processed scope."""
    return [
        n
        for n in HD["spatial"]["osm"]["road_neighbours"].get(country, [])
        if n in hd_countries()
    ]


def road_strip_inputs(wildcards):
    """Filtered OSM extracts of the country's land neighbours."""
    return {
        f"pbf_{n}": f"{SPATIAL_DIR}/raw/osm/{n}_roads.osm.pbf"
        for n in road_neighbours(wildcards.country)
    }


rule prepare_heavy_duty_road_strip:
    input:
        unpack(road_strip_inputs),
        edges=rules.prepare_heavy_duty_road_graph.output.edges,
        nodes=rules.prepare_heavy_duty_road_graph.output.nodes,
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        edges=f"{SPATIAL_DIR}/roads/{{country}}_strip_edges.parquet",
        nodes=f"{SPATIAL_DIR}/roads/{{country}}_strip_nodes.parquet",
    log:
        "<logs>/prepare_heavy_duty_road_strip_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        neighbours=lambda wc: road_neighbours(wc.country),
        classes=config["heavy_duty"]["short_haul"]["network"]["classes"],
        strip_km=HD["spatial"]["osm"]["strip_km"],
        sea_fill_km=HD["spatial"]["osm"]["sea_fill_km"],
    message:
        "Routing graph of {wildcards.country}: its roads + a strip of its land neighbours."
    script:
        "../scripts/prepare_heavy_duty_road_strip.py"


rule split_etisplus_country_segments:
    input:
        od_flows=f"{HD_DIR}/etisplus/od_flows.csv",
        regions=f"{HD_DIR}/etisplus/regions.csv",
        edges=f"{HD_DIR}/etisplus/edges.csv",
        nodes=f"{HD_DIR}/etisplus/nodes.csv",
        grid=rules.prepare_heavy_duty_grid.output.raster,
        polygons=rules.prepare_heavy_duty_grid.output.polygons,
    output:
        segments=f"{HD_DIR}/etisplus_country_segments.parquet",
        crossings=f"{HD_DIR}/etisplus_country_crossings.parquet",
    log:
        "<logs>/split_etisplus_country_segments.log",
    conda:
        "../envs/module.yaml"
    params:
        codes=HD["country_codes"],
        flow_column=HD["etisplus"]["flow_column"],
        chunk_rows=HD["etisplus"]["chunk_rows"],
    message:
        "ETISplus routes cut into their parts inside each country (one pass, about 10 minutes)."
    script:
        "../scripts/split_etisplus_country_segments.py"


rule route_heavy_duty_network:
    input:
        **spatial_inputs(),
        edges=rules.prepare_heavy_duty_road_graph.output.edges,
        nodes=rules.prepare_heavy_duty_road_graph.output.nodes,
        strip_edges=rules.prepare_heavy_duty_road_strip.output.edges,
        strip_nodes=rules.prepare_heavy_duty_road_strip.output.nodes,
        segments=rules.split_etisplus_country_segments.output.segments,
        crossings=rules.split_etisplus_country_segments.output.crossings,
        regions=f"{HD_DIR}/etisplus/regions.csv",
        etis_nodes=f"{HD_DIR}/etisplus/nodes.csv",
    output:
        vkm=f"{SPATIAL_DIR}/roads/{{country}}_long_haul_vkm.parquet",
    log:
        "<logs>/route_heavy_duty_network_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        epochs=short_haul_epochs(),
        versions=HD["spatial"]["nuts3"]["versions"],
        codes=HD["country_codes"],
        reference_year=config["heavy_duty"]["reference_year"],
        routing=HD["spatial"]["routing"],
    message:
        "Long-haul and international truck-km of {wildcards.country}: ETISplus segments routed on its roads."
    script:
        "../scripts/route_heavy_duty_network.py"


rule walk_heavy_duty_short_haul:
    input:
        **spatial_inputs(),
        edges=rules.prepare_heavy_duty_road_graph.output.edges,
        nodes=rules.prepare_heavy_duty_road_graph.output.nodes,
        distance_classes=f"{HD_DIR}/eurostat/road_go_ta_dc.csv",
    output:
        vkm=f"{SPATIAL_DIR}/roads/{{country}}_short_haul_vkm.parquet",
    log:
        "<logs>/walk_heavy_duty_short_haul_{country}.log",
    wildcard_constraints:
        country=r"[A-Z]{3}",
    conda:
        "../envs/module.yaml"
    params:
        epochs=short_haul_epochs(),
        versions=HD["spatial"]["nuts3"]["versions"],
        codes=HD["country_codes"],
        reference_year=config["heavy_duty"]["reference_year"],
        walk=HD["spatial"]["walk"],
        snap_km=HD["spatial"]["routing"]["snap_km"],
    message:
        "Short-haul truck-km of {wildcards.country} on its roads by the random walk."
    script:
        "../scripts/walk_heavy_duty_short_haul.py"
