
import { useCallback, useEffect, useMemo, useState } from 'react';
import {
    ActivityIndicator,
    Pressable,
    ScrollView,
    StyleSheet,
    Text,
    View,
    useColorScheme,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import { WebView } from 'react-native-webview';
import * as Location from 'expo-location';
import { useFocusEffect } from 'expo-router';

import { Colors, Spacing, ThemeTokens, Typography } from '@/constants/theme';
import { Ionicons } from '@expo/vector-icons';
import {
    getObservations,
    type Observation,
} from '@/services/observationService';

const PAGE_SIZE = 20;

interface MapLocation {
    latitude: number;
    longitude: number;
}

interface MapViewState {
    latitude: number;
    longitude: number;
    zoom: number;
}

function escapeJsonForHtml(value: unknown): string {
    return JSON.stringify(value)
        .replace(/</g, '\\u003c')
        .replace(/>/g, '\\u003e')
        .replace(/&/g, '\\u0026');
}

function createMapHtml(
    observations: Observation[],
    deviceLocation: MapLocation | null,
    darkMode: boolean,
    initialView: MapViewState | null
): string {
    const markers = observations
        .filter(
            item =>
                typeof item.latitude === 'number' &&
                typeof item.longitude === 'number' &&
                Number.isFinite(item.latitude) &&
                Number.isFinite(item.longitude) &&
                item.latitude >= -90 &&
                item.latitude <= 90 &&
                item.longitude >= -180 &&
                item.longitude <= 180
        )
        .map(item => ({
            id: item.id,
            latitude: item.latitude,
            longitude: item.longitude,
            date: item.observed_at,
            potholeCount: item.pothole_count,
            confidence: item.average_confidence,
        }));

    const mapData = escapeJsonForHtml({
        markers,
        deviceLocation,
        initialView,
    });

    const background = darkMode ? '#111A16' : '#F7F8F6';
    const textColor = darkMode ? '#F2F5F3' : '#17231F';

    return `<!DOCTYPE html>
<html>
<head>
    <meta name="viewport"
        content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">

    <link
        rel="stylesheet"
        href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    />

    <style>
        html, body, #map {
            width: 100%;
            height: 100%;
            margin: 0;
            padding: 0;
            overflow: hidden;
            background: ${background};
            touch-action: none;
        }

        #map {
            position: absolute;
            inset: 0;
        }

        .leaflet-popup-content-wrapper,
        .leaflet-popup-tip {
            background: ${darkMode ? '#1B2721' : '#FFFFFF'};
            color: ${textColor};
        }

        .popup-title {
            font-weight: 700;
            font-size: 14px;
            margin-bottom: 7px;
        }

        .popup-line {
            font-size: 12px;
            line-height: 1.6;
        }

        .pothole-marker {
            background: #D94B45;
            border: 2px solid #FFFFFF;
            border-radius: 50%;
            box-shadow: 0 2px 5px rgba(0,0,0,0.3);
            color: white;
            font-size: 10px;
            font-weight: 800;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .device-marker {
            width: 24px;
            height: 24px;
            background: #27845B;
            border: 3px solid #FFFFFF;
            border-radius: 50% 50% 50% 0;
            transform: rotate(-45deg);
            box-shadow: 0 2px 6px rgba(0,0,0,0.35);
            position: relative;
        }

        .device-marker::after {
            content: '';
            position: absolute;
            width: 7px;
            height: 7px;
            background: #FFFFFF;
            border-radius: 50%;
            top: 6px;
            left: 6px;
        }

        .leaflet-control-attribution {
            font-size: 10px !important;
        }

        .leaflet-control-zoom a {
            width: 38px !important;
            height: 38px !important;
            line-height: 38px !important;
            font-size: 22px !important;
        }

        .leaflet-touch .leaflet-bar {
            border: none;
            box-shadow: 0 2px 7px rgba(0,0,0,0.2);
        }
    </style>
</head>

<body>
    <div id="map"></div>

    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

    <script>
        const data = ${mapData};

        const fallbackCenter = [14.5995, 120.9842];

        const map = L.map('map', {
            zoomControl: true,
            attributionControl: true,
            dragging: true,
            touchZoom: true,
            doubleClickZoom: true,
            scrollWheelZoom: true,
            boxZoom: true,
            keyboard: true
        });

        L.tileLayer(
            'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
            {
                maxZoom: 19,
                attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
            }
        ).addTo(map);

        const bounds = [];

        data.markers.forEach(item => {
            const icon = L.divIcon({
                className: '',
                html:
                    '<div class="pothole-marker" style="width:24px;height:24px;">' +
                    item.potholeCount +
                    '</div>',
                iconSize: [24, 24],
                iconAnchor: [12, 12]
            });

            const marker = L.marker(
                [item.latitude, item.longitude],
                { icon }
            ).addTo(map);

            const date = new Date(item.date);

            const dateText = Number.isNaN(date.getTime())
                ? 'Unknown date'
                : date.toLocaleString();

            const confidence = item.confidence === null
                ? 'N/A'
                : (item.confidence * 100).toFixed(1) + '%';

            marker.bindPopup(
                '<div class="popup-title">Observation #' + item.id + '</div>' +
                '<div class="popup-line">Potholes: ' + item.potholeCount + '</div>' +
                '<div class="popup-line">Confidence: ' + confidence + '</div>' +
                '<div class="popup-line">Date: ' + dateText + '</div>'
            );

            bounds.push([item.latitude, item.longitude]);
        });

        if (data.deviceLocation) {
            const location = data.deviceLocation;

            const deviceIcon = L.divIcon({
                className: '',
                html: '<div class="device-marker"></div>',
                iconSize: [24, 24],
                iconAnchor: [12, 24]
            });

            L.marker(
                [location.latitude, location.longitude],
                { icon: deviceIcon }
            )
            .addTo(map)
            .bindPopup('Your current device location');

            bounds.push([
                location.latitude,
                location.longitude
            ]);
        }

        if (data.initialView) {
            map.setView(
                [
                    data.initialView.latitude,
                    data.initialView.longitude
                ],
                data.initialView.zoom
            );
        } else if (bounds.length > 0) {
            map.fitBounds(bounds, {
                padding: [35, 35],
                maxZoom: 16
            });
        } else if (data.deviceLocation) {
            map.setView(
                [
                    data.deviceLocation.latitude,
                    data.deviceLocation.longitude
                ],
                15
            );
        } else {
            map.setView(fallbackCenter, 12);
        }

        // Send the current map position and zoom to React Native.
        function sendMapView() {
            const center = map.getCenter();

            window.ReactNativeWebView.postMessage(
                JSON.stringify({
                    type: 'MAP_VIEW',
                    latitude: center.lat,
                    longitude: center.lng,
                    zoom: map.getZoom()
                })
            );
        }

        map.on('moveend', sendMapView);
        map.on('zoomend', sendMapView);

        // Tell React Native that the map is ready.
        setTimeout(function () {
            map.invalidateSize();
            sendMapView();
        }, 300);
    </script>
</body>
</html>`;
}

export default function MapScreen() {
    const scheme = useColorScheme();
    const isDark = scheme === 'dark';
    const colors = Colors[isDark ? 'dark' : 'light'];
    const insets = useSafeAreaInsets();

    const [observations, setObservations] = useState<Observation[]>([]);
    const [total, setTotal] = useState(0);
    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const [deviceLocation, setDeviceLocation] =
        useState<MapLocation | null>(null);

    const [locationStatus, setLocationStatus] = useState(
        'Location permission not requested yet'
    );

    const [locationLoading, setLocationLoading] = useState(false);
    const [fullScreen, setFullScreen] = useState(false);

    const [mapView, setMapView] = useState<MapViewState | null>(null);

    const loadObservations = useCallback(async (refresh = false) => {
        try {
            setError(null);

            if (refresh) {
                setRefreshing(true);
            } else {
                setLoading(true);
            }

            let allObservations: Observation[] = [];
            let offset = 0;
            let hasMore = true;
            let reportedTotal = 0;

            while (hasMore) {
                const result = await getObservations(PAGE_SIZE, offset);

                allObservations = [
                    ...allObservations,
                    ...result.observations,
                ];

                reportedTotal = result.total;
                offset += result.observations.length;
                hasMore = result.has_more;

                if (result.observations.length === 0) {
                    break;
                }
            }

            setObservations(allObservations);
            setTotal(reportedTotal);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to load map observations.'
            );
        } finally {
            setLoading(false);
            setRefreshing(false);
        }
    }, []);

    useFocusEffect(
        useCallback(() => {
            loadObservations(true);
        }, [loadObservations])
    );

    const enableLocation = async () => {
        try {
            setLocationLoading(true);

            const permission =
                await Location.requestForegroundPermissionsAsync();

            if (!permission.granted) {
                setLocationStatus('Location permission denied');
                setDeviceLocation(null);
                return;
            }

            const position = await Location.getCurrentPositionAsync({
                accuracy: Location.Accuracy.Balanced,
            });

            setDeviceLocation({
                latitude: position.coords.latitude,
                longitude: position.coords.longitude,
            });

            setLocationStatus('Current device location available');
        } catch (err) {
            setLocationStatus(
                err instanceof Error
                    ? err.message
                    : 'Unable to retrieve device location'
            );
        } finally {
            setLocationLoading(false);
        }
    };

    const mappedObservations = observations.filter(
        item =>
            typeof item.latitude === 'number' &&
            typeof item.longitude === 'number' &&
            Number.isFinite(item.latitude) &&
            Number.isFinite(item.longitude) &&
            item.latitude >= -90 &&
            item.latitude <= 90 &&
            item.longitude >= -180 &&
            item.longitude <= 180
    );

    const totalPotholes = observations.reduce(
        (sum, item) => sum + item.pothole_count,
        0
    );

    const mapHtml = useMemo(
        () => createMapHtml(
            observations,
            deviceLocation,
            isDark,
            mapView
        ),
        [observations, deviceLocation, isDark, mapView]
    );

    const handleMapMessage = (event: { nativeEvent: { data: string } }) => {
        try {
            const message = JSON.parse(event.nativeEvent.data);

            if (
                message.type === 'MAP_VIEW' &&
                Number.isFinite(message.latitude) &&
                Number.isFinite(message.longitude) &&
                Number.isFinite(message.zoom)
            ) {
                setMapView({
                    latitude: message.latitude,
                    longitude: message.longitude,
                    zoom: message.zoom,
                });
            }
        } catch {
            // Ignore messages that are not valid map state updates.
        }
    };

    const toggleFullScreen = () => {
        setFullScreen(current => !current);
    };

    const renderMap = (expanded: boolean) => (
        <View
            style={[
                styles.mapContainer,
                expanded
                    ? styles.fullScreenMap
                    : styles.normalMap,
                {
                    backgroundColor: colors.backgroundSelected,
                    borderColor: colors.border,
                },
            ]}
        >
            {loading && observations.length === 0 ? (
                <View style={styles.mapMessage}>
                    <ActivityIndicator size="large" color={colors.primary} />
                    <Text
                        style={[
                            styles.mapMessageText,
                            { color: colors.textSecondary },
                        ]}
                    >
                        Loading map observations...
                    </Text>
                </View>
            ) : error && observations.length === 0 ? (
                <View style={styles.mapMessage}>
                    <Text style={{ fontSize: 30 }}>⚠️</Text>
                    <Text
                        style={[
                            styles.mapMessageText,
                            { color: colors.danger },
                        ]}
                    >
                        Unable to load map observations.
                    </Text>
                </View>
            ) : (
                <WebView
                    key={`map-${expanded}`}
                    source={{ html: mapHtml }}
                    originWhitelist={['*']}
                    javaScriptEnabled
                    domStorageEnabled
                    nestedScrollEnabled
                    setBuiltInZoomControls={false}
                    setDisplayZoomControls={false}
                    scrollEnabled={false}
                    bounces={false}
                    style={styles.webView}
                    onMessage={handleMapMessage}
                    onError={() =>
                        setError(
                            'Unable to display the map. Check your internet connection.'
                        )
                    }
                    onLoadEnd={() => {
                        // Allow Leaflet to recalculate its dimensions.
                    }}
                />
            )}

            <Pressable
                onPress={toggleFullScreen}
                style={({ pressed }) => [
                    styles.fullScreenButton,
                    {
                        backgroundColor: colors.backgroundElement,
                        borderColor: colors.border,
                    },
                    pressed && styles.pressed,
                ]}
            >
                <Text
                    style={[
                        styles.fullScreenButtonText,
                        { color: colors.text },
                    ]}
                >
                    {expanded ? '✕' : '⛶'}
                </Text>
            </Pressable>
        </View>
    );

    return (
        <SafeAreaView
            style={[
                styles.safeArea,
                { backgroundColor: colors.background },
            ]}
            edges={['top']}
        >
            {fullScreen ? (
                <View style={styles.fullScreenWrapper}>
                    {renderMap(true)}
                </View>
            ) : (
                <ScrollView
                    contentContainerStyle={[
                        styles.container,
                        { paddingBottom: insets.bottom + 95 },
                    ]}
                    showsVerticalScrollIndicator={false}
                    nestedScrollEnabled
                >
                    <View style={styles.header}>
                        <View style={styles.headerTextGroup}>
                            <Text
                                style={[
                                    styles.title,
                                    Typography.heading,
                                    { color: ThemeTokens.text },
                                ]}
                            >
                                Pothole Map
                            </Text>

                            <Text
                                style={[
                                    styles.subtitle,
                                    Typography.body,
                                    { color: ThemeTokens.textMuted },
                                ]}
                            >
                                Explore recorded pothole observations.
                            </Text>
                        </View>

                        <View style={styles.headerIcon}>
                            <Ionicons name="location-outline" size={22} color={ThemeTokens.primary} />
                        </View>
                    </View>

                    {renderMap(false)}

                    <View style={styles.card}>
                        <View style={styles.sectionHeader}>
                            <View style={styles.locationIcon}>
                                <Ionicons name="navigate-outline" size={20} color={ThemeTokens.primary} />
                            </View>

                            <View style={styles.flex}>
                                <Text
                                    style={[
                                        styles.cardTitle,
                                        Typography.headingSemiBold,
                                        { color: ThemeTokens.text },
                                    ]}
                                >
                                    Device Location
                                </Text>

                                <Text
                                    style={[
                                        styles.cardSubtitle,
                                        Typography.body,
                                        { color: ThemeTokens.textMuted },
                                    ]}
                                >
                                    {locationStatus}
                                </Text>
                            </View>

                            <View
                                style={[
                                    styles.statusDot,
                                    {
                                        backgroundColor: deviceLocation
                                            ? ThemeTokens.primary
                                            : ThemeTokens.accent,
                                    },
                                ]}
                            />
                        </View>

                        <Text
                            style={[
                                styles.helperText,
                                Typography.body,
                                { color: ThemeTokens.textMuted },
                            ]}
                        >
                            Your current position will appear on the map
                            after you grant location permission. Your
                            location is not saved as an observation.
                        </Text>

                        <Pressable
                            onPress={enableLocation}
                            disabled={locationLoading}
                            style={({ pressed }) => [
                                styles.locationButton,
                                pressed && styles.pressed,
                                locationLoading && styles.disabled,
                            ]}
                        >
                            {locationLoading ? (
                                <ActivityIndicator color={ThemeTokens.primaryDark} />
                            ) : (
                                <Text style={[styles.locationButtonText, Typography.headingSemiBold]}>
                                    {deviceLocation
                                        ? 'Update My Location'
                                        : 'Enable Location'}
                                </Text>
                            )}
                        </Pressable>
                    </View>

                    <View style={styles.summarySection}>
                        <View style={styles.summaryHeading}>
                            <Text
                                style={[
                                    styles.sectionTitle,
                                    { color: colors.text },
                                ]}
                            >
                                Map Summary
                            </Text>

                            <Text
                                style={[
                                    styles.summaryNote,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                Recorded observations
                            </Text>
                        </View>

                        <View style={styles.statsRow}>
                            <View
                                style={[
                                    styles.statCard,
                                    {
                                        backgroundColor:
                                            colors.backgroundElement,
                                        borderColor: colors.border,
                                    },
                                ]}
                            >
                                <Text
                                    style={[
                                        styles.statValue,
                                        { color: colors.text },
                                    ]}
                                >
                                    {total}
                                </Text>

                                <Text
                                    style={[
                                        styles.statLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    Total observations
                                </Text>
                            </View>

                            <View
                                style={[
                                    styles.statCard,
                                    {
                                        backgroundColor:
                                            colors.backgroundElement,
                                        borderColor: colors.border,
                                    },
                                ]}
                            >
                                <Text
                                    style={[
                                        styles.statValue,
                                        { color: colors.text },
                                    ]}
                                >
                                    {mappedObservations.length}
                                </Text>

                                <Text
                                    style={[
                                        styles.statLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    Mapped reports
                                </Text>
                            </View>
                        </View>

                        <View style={styles.statsRow}>
                            <View
                                style={[
                                    styles.statCard,
                                    {
                                        backgroundColor:
                                            colors.backgroundElement,
                                        borderColor: colors.border,
                                    },
                                ]}
                            >
                                <Text
                                    style={[
                                        styles.statValue,
                                        { color: colors.text },
                                    ]}
                                >
                                    {totalPotholes}
                                </Text>

                                <Text
                                    style={[
                                        styles.statLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    Potholes detected
                                </Text>
                            </View>

                            <View
                                style={[
                                    styles.statCard,
                                    {
                                        backgroundColor:
                                            colors.backgroundElement,
                                        borderColor: colors.border,
                                    },
                                ]}
                            >
                                <Text
                                    style={[
                                        styles.statValue,
                                        { color: colors.text },
                                    ]}
                                >
                                    {Math.max(
                                        total - mappedObservations.length,
                                        0
                                    )}
                                </Text>

                                <Text
                                    style={[
                                        styles.statLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    Without GPS
                                </Text>
                            </View>
                        </View>
                    </View>

                    <View style={styles.legendSection}>
                        <Text
                            style={[
                                styles.sectionTitle,
                                { color: colors.text },
                            ]}
                        >
                            Map Legend
                        </Text>

                        <View
                            style={[
                                styles.legendCard,
                                {
                                    backgroundColor:
                                        colors.backgroundElement,
                                    borderColor: colors.border,
                                },
                            ]}
                        >
                            <View style={styles.legendItem}>
                                <View
                                    style={[
                                        styles.legendDot,
                                        { backgroundColor: '#D94B45' },
                                    ]}
                                />
                                <Text
                                    style={[
                                        styles.legendText,
                                        { color: colors.text },
                                    ]}
                                >
                                    Pothole observation
                                </Text>
                            </View>

                            <View style={styles.legendItem}>
                                <View style={styles.legendPin}>
                                    <View style={styles.legendPinCenter} />
                                </View>
                                <Text
                                    style={[
                                        styles.legendText,
                                        { color: colors.text },
                                    ]}
                                >
                                    Current device location
                                </Text>
                            </View>
                        </View>
                    </View>

                    {error && (
                        <View
                            style={[
                                styles.errorCard,
                                {
                                    backgroundColor:
                                        colors.backgroundElement,
                                    borderColor: colors.danger,
                                },
                            ]}
                        >
                            <Text
                                style={[
                                    styles.errorText,
                                    { color: colors.danger },
                                ]}
                            >
                                {error}
                            </Text>

                            <Pressable
                                onPress={() => loadObservations(true)}
                            >
                                <Text
                                    style={[
                                        styles.retryText,
                                        { color: colors.primary },
                                    ]}
                                >
                                    Try again
                                </Text>
                            </Pressable>
                        </View>
                    )}

                    <Pressable
                        onPress={() => loadObservations(true)}
                        disabled={refreshing}
                        style={styles.refreshButton}
                    >
                        {refreshing ? (
                            <ActivityIndicator color={colors.primary} />
                        ) : (
                            <Text
                                style={[
                                    styles.retryText,
                                    { color: colors.primary },
                                ]}
                            >
                                Refresh map data
                            </Text>
                        )}
                    </Pressable>

                    <Text
                        style={[
                            styles.footer,
                            { color: colors.textSecondary },
                        ]}
                    >
                        Pothole Detection and GPS-Assisted Mapping System
                        Using YOLOv8
                    </Text>
                </ScrollView>
            )}
        </SafeAreaView>
    );
}

const styles = StyleSheet.create({
    safeArea: {
        flex: 1,
    },
    container: {
        padding: Spacing.three,
        paddingBottom: Spacing.six,
    },
    header: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: Spacing.four,
    },
    headerTextGroup: {
        flex: 1,
        paddingRight: Spacing.two,
    },
    eyebrow: {
        fontSize: 11,
        fontWeight: '700',
        letterSpacing: 1.2,
        marginBottom: 5,
    },
    title: {
        fontSize: 28,
        fontWeight: '800',
        letterSpacing: -0.6,
    },
    subtitle: {
        fontSize: 14,
        marginTop: 5,
    },
    headerIcon: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        alignItems: 'center',
        justifyContent: 'center',
    },
    mapContainer: {
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        overflow: 'hidden',
        position: 'relative',
    },
    normalMap: {
        height: 300,
        marginBottom: 16,
    },
    fullScreenMap: {
        flex: 1,
        width: '100%',
        height: '100%',
        borderRadius: 0,
        borderWidth: 0,
    },
    fullScreenWrapper: {
        flex: 1,
    },
    webView: {
        flex: 1,
        backgroundColor: 'transparent',
    },
    fullScreenButton: {
        position: 'absolute',
        top: 12,
        right: 12,
        zIndex: 10,
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        alignItems: 'center',
        justifyContent: 'center',
        elevation: 4,
    },
    fullScreenButtonText: {
        fontSize: 20,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    mapMessage: {
        flex: 1,
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
        gap: 12,
    },
    mapMessageText: {
        fontSize: 13,
        textAlign: 'center',
        color: ThemeTokens.textMuted,
    },
    card: {
        padding: 20,
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        backgroundColor: ThemeTokens.card,
        marginBottom: 16,
    },
    sectionHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    locationIcon: {
        width: 44,
        height: 44,
        borderRadius: 14,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        alignItems: 'center',
        justifyContent: 'center',
    },
    flex: {
        flex: 1,
    },
    cardTitle: {
        fontSize: 15,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    cardSubtitle: {
        fontSize: 12,
        marginTop: 4,
        color: ThemeTokens.textMuted,
    },
    statusDot: {
        width: 9,
        height: 9,
        borderRadius: 5,
    },
    helperText: {
        fontSize: 12,
        lineHeight: 18,
        marginTop: 14,
        color: ThemeTokens.textMuted,
    },
    locationButton: {
        height: ThemeTokens.buttonHeight,
        borderRadius: 26,
        backgroundColor: ThemeTokens.primary,
        alignItems: 'center',
        justifyContent: 'center',
        marginTop: 16,
    },
    locationButtonText: {
        color: ThemeTokens.primaryDark,
        fontSize: 15,
        fontWeight: '700',
    },
    pressed: {
        opacity: 0.8,
        transform: [{ scale: 0.985 }],
    },
    disabled: {
        opacity: 0.5,
    },
    summarySection: {
        marginBottom: 16,
        gap: 10,
    },
    summaryHeading: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: 4,
    },
    sectionTitle: {
        fontSize: 18,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    summaryNote: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    statsRow: {
        flexDirection: 'row',
        gap: 12,
    },
    statCard: {
        flex: 1,
        padding: 16,
        borderRadius: 20,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        backgroundColor: ThemeTokens.card,
        gap: 4,
    },
    statValue: {
        fontSize: 32,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    statLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    legendSection: {
        marginBottom: 16,
    },
    legendCard: {
        padding: 18,
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        backgroundColor: ThemeTokens.card,
        marginTop: 8,
        gap: 14,
    },
    legendItem: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    legendDot: {
        width: 12,
        height: 12,
        borderRadius: 6,
        backgroundColor: '#FF5C5C',
    },
    legendPin: {
        width: 14,
        height: 14,
        borderRadius: 4,
        borderWidth: 2,
        borderColor: ThemeTokens.primary,
        backgroundColor: 'transparent',
    },
    legendPinCenter: {
        display: 'none',
    },
    legendText: {
        fontSize: 13,
        fontWeight: '500',
        color: ThemeTokens.text,
    },
    errorCard: {
        borderWidth: 1,
        borderRadius: 14,
        padding: 14,
        marginBottom: 14,
        backgroundColor: ThemeTokens.card,
        borderColor: ThemeTokens.destructive,
        gap: 10,
    },
    errorText: {
        fontSize: 12,
        lineHeight: 18,
        color: ThemeTokens.destructive,
    },
    retryText: {
        fontSize: 14,
        fontWeight: '700',
        textAlign: 'center',
        color: ThemeTokens.primary,
        padding: 8,
    },
    refreshButton: {
        alignItems: 'center',
        justifyContent: 'center',
        minHeight: 44,
        paddingVertical: 10,
    },
    footer: {
        fontSize: 11,
        lineHeight: 17,
        textAlign: 'center',
        marginTop: 8,
        color: ThemeTokens.textMuted,
    },
});
