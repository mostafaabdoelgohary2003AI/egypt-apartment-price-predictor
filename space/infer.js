// Shared inference helpers for the static page (browser + node parity check).
export const ANCHOR_KEYS = ["downtown_cairo","new_cairo","6th_of_october","alexandria","north_coast","hurghada","new_capital"];

export function haversine(lat1, lon1, lat2, lon2) {
  const R = 6371.0, rad = Math.PI / 180;
  const p1 = lat1 * rad, p2 = lat2 * rad;
  const dp = p2 - p1, dl = (lon2 - lon1) * rad;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

export function buildVector(meta, input) {
  const d = meta.districts[input.district] || meta.districts[input.city] || {};
  const lat = d.lat, lon = d.lon;
  const vals = {};
  vals.areaSqm = input.area;
  vals.logArea = Math.log(input.area);
  vals.bedrooms = input.bedrooms;
  vals.bathrooms = input.bathrooms;
  vals.areaPerBedroom = input.area / Math.max(1, input.bedrooms);
  vals.bathroomsPerBedroom = input.bathrooms / Math.max(1, input.bedrooms);
  vals.amenityCount = (input.amenities ?? d.amenities ?? 8);
  vals.finishingScore = input.finishing === "Not specified" ? NaN
      : (meta.finishingScore[input.finishing] ?? meta.finishingScore[d.finishing] ?? NaN);
  vals.monthsToDelivery = input.completion === "Off-Plan" ? Math.max(0, (input.delivery_year - 2026) * 12) : 0;
  vals.daysListed = d.daysListed ?? NaN;
  vals.latitude = lat;
  vals.longitude = lon;
  vals.distDowntownKm = haversine(lat, lon, ...meta.anchors.downtown_cairo);
  vals.distNearestAnchorKm = Math.min(...ANCHOR_KEYS.map(k => haversine(lat, lon, meta.anchors[k][0], meta.anchors[k][1])));
  vals.districtFreq = meta.districtFreq[input.district] ?? 0;
  vals.cityFreq = meta.cityFreq[input.city] ?? 0;
  vals.districtPpm = d.ppm ?? 56000;
  vals.compoundPpm = d.compoundPpm ?? 56000;
  vals.isOffPlan = input.completion === "Off-Plan" ? 1 : 0;
  vals.hasCompound = 1;
  vals.hasDeveloper = 1;
  vals.isVerified = 0;
  vals.isFurnished = d.furnished ? 1 : 0;
  vals.isCoastal = meta.coastalCities.includes(input.city) ? 1 : 0;
  for (const c of meta.cityLevels) vals["city__" + c] = input.city === c ? 1 : 0;
  for (const s of (meta.sellerLevels || [])) vals["sellerType__" + s] = d.seller === s ? 1 : 0;
  const bucket = meta.districtLevels.includes(input.district) ? input.district : "Other";
  for (const b of meta.districtLevels) vals["districtBucket__" + b] = bucket === b ? 1 : 0;
  return Float32Array.from(meta.featureOrder.map(k => {
    const v = vals[k];
    return (v === undefined || v === null || Number.isNaN(v)) ? NaN : v;
  }));
}

export function priceFromLog(logValue) { return Math.expm1(logValue); }
