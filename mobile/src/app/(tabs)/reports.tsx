
import { useCallback, useState } from 'react';
import {
    View,
    Text,
    StyleSheet,
    ScrollView,
    Pressable,
    Image,
    RefreshControl,
    ActivityIndicator,
    Alert,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import { useRouter, useFocusEffect } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';

import { Spacing, ThemeTokens, Typography } from '@/constants/theme';
import { API_ENDPOINTS } from '@/constants/api';
import {
    getReports,
    getReportsSummary,
    deleteReport,
    type Report,
    type ReportSummary,
} from '@/services/reportService';

const PAGE_SIZE = 20;

function formatDate(value: string): string {
    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return 'Unknown date';
    }

    return date.toLocaleString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: 'numeric',
        minute: '2-digit',
    });
}

function formatConfidence(value: number | null): string {
    if (value === null) return 'N/A';
    return `${(value * 100).toFixed(1)}%`;
}

export default function ReportsScreen() {
    const router = useRouter();
    const insets = useSafeAreaInsets();

    const [reports, setReports] = useState<Report[]>([]);
    const [summary, setSummary] = useState<ReportSummary>({
        total_reports: 0,
        total_potholes_detected: 0,
    });

    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);
    const [loadingMore, setLoadingMore] = useState(false);
    const [deletingReportId, setDeletingReportId] = useState<number | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [hasMore, setHasMore] = useState(false);

    const loadReports = useCallback(async (isRefresh = false) => {
        if (isRefresh) {
            setRefreshing(true);
        } else {
            setLoading(true);
        }

        setError(null);

        try {
            const [listResult, summaryResult] = await Promise.all([
                getReports(PAGE_SIZE, 0),
                getReportsSummary(),
            ]);

            setReports(listResult.reports);
            setSummary(summaryResult);
            setHasMore(listResult.has_more);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to retrieve your reports.'
            );
        } finally {
            setLoading(false);
            setRefreshing(false);
        }
    }, []);

    useFocusEffect(
        useCallback(() => {
            loadReports(true);
        }, [loadReports])
    );

    const loadMoreReports = async () => {
        if (loadingMore || !hasMore || loading) return;

        setLoadingMore(true);

        try {
            const result = await getReports(PAGE_SIZE, reports.length);

            setReports((previous) => [...previous, ...result.reports]);
            setHasMore(result.has_more);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to load more reports.'
            );
        } finally {
            setLoadingMore(false);
        }
    };

    const openReport = (report: Report) => {
        router.push(`/observation/${report.observation_id}`);
    };

    const handleDeleteReport = (report: Report) => {
        if (deletingReportId !== null) return;

        Alert.alert(
            'Delete Report',
            `Are you sure you want to delete this saved report?\n\nThis will remove the saved report but will keep its original observation in History.`,
            [
                {
                    text: 'Cancel',
                    style: 'cancel',
                },
                {
                    text: 'Delete',
                    style: 'destructive',
                    onPress: async () => {
                        setDeletingReportId(report.id);

                        try {
                            await deleteReport(report.id);

                            // Remove the deleted report immediately.
                            setReports((previous) =>
                                previous.filter((item) => item.id !== report.id)
                            );

                            // Refresh the summary and report list from the backend.
                            const [listResult, summaryResult] = await Promise.all([
                                getReports(PAGE_SIZE, 0),
                                getReportsSummary(),
                            ]);

                            setReports(listResult.reports);
                            setSummary(summaryResult);
                            setHasMore(listResult.has_more);

                            Alert.alert(
                                'Report Deleted',
                                `The report was successfully deleted. Your original observation remains in History.`
                            );
                        } catch (err) {
                            Alert.alert(
                                'Deletion Failed',
                                err instanceof Error
                                    ? err.message
                                    : 'Unable to delete this report. Please try again.'
                            );

                            // Reload the list in case the deletion succeeded
                            // but refreshing the summary failed.
                            await loadReports(true);
                        } finally {
                            setDeletingReportId(null);
                        }
                    },
                },
            ],
            { cancelable: true }
        );
    };

    const renderReportCard = (report: Report) => {
        const isDeleting = deletingReportId === report.id;

        return (
            <View key={report.id} style={styles.reportCard}>
                {/* Card Top Row: Formatted Date title + Source pill on left, Circular delete on right */}
                <View style={styles.cardTopRow}>
                    <View style={styles.cardTopLeft}>
                        <Text style={[styles.reportTitle, Typography.headingSemiBold]}>
                            {formatDate(report.observed_at)}
                        </Text>
                        <View style={styles.sourceBadge}>
                            <Text style={[styles.sourceBadgeText, Typography.bodySemiBold]}>
                                {report.source === 'camera' ? 'Camera' : 'Gallery'}
                            </Text>
                        </View>
                    </View>

                    <Pressable
                        onPress={() => handleDeleteReport(report)}
                        disabled={deletingReportId !== null}
                        accessibilityRole="button"
                        accessibilityLabel="Delete report"
                        style={({ pressed }) => [
                            styles.deleteButton,
                            pressed && styles.pressed,
                            deletingReportId !== null && !isDeleting && styles.disabledButton,
                        ]}
                    >
                        {isDeleting ? (
                            <ActivityIndicator
                                size="small"
                                color={ThemeTokens.destructive}
                            />
                        ) : (
                            <Ionicons
                                name="trash-outline"
                                size={18}
                                color={ThemeTokens.destructive}
                            />
                        )}
                    </Pressable>
                </View>

                {/* Card Body: Thumbnail + 2 metric columns */}
                <Pressable
                    onPress={() => openReport(report)}
                    disabled={deletingReportId !== null}
                    style={({ pressed }) => [
                        pressed && styles.pressed,
                    ]}
                >
                    <View style={styles.cardContent}>
                        <Image
                            source={{
                                uri: API_ENDPOINTS.observationImage(
                                    report.observation_id
                                ),
                            }}
                            style={styles.thumbnail}
                            resizeMode="cover"
                        />

                        <View style={styles.metricsContainer}>
                            <View style={styles.metricColumn}>
                                <Text style={[styles.metricValue, Typography.heading]}>
                                    {report.pothole_count}
                                </Text>
                                <Text style={[styles.metricLabel, Typography.body]}>
                                    Potholes
                                </Text>
                            </View>

                            <View style={styles.metricColumn}>
                                <Text
                                    style={[
                                        styles.metricValue,
                                        styles.confidenceValue,
                                        Typography.heading,
                                    ]}
                                >
                                    {formatConfidence(report.average_confidence)}
                                </Text>
                                <Text style={[styles.metricLabel, Typography.body]}>
                                    Avg. confidence
                                </Text>
                            </View>
                        </View>
                    </View>

                    {/* Card Footer: Info tag + View details */}
                    <View style={styles.cardFooter}>
                        <View style={styles.locationContainer}>
                            <Ionicons
                                name="document-text-outline"
                                size={14}
                                color={ThemeTokens.textMuted}
                            />
                            <Text
                                style={[styles.locationText, Typography.body]}
                                numberOfLines={1}
                            >
                                Verified hazard report
                            </Text>
                        </View>

                        <Text style={[styles.viewDetails, Typography.bodySemiBold]}>
                            View details →
                        </Text>
                    </View>
                </Pressable>
            </View>
        );
    };

    return (
        <SafeAreaView style={styles.safeArea} edges={['top']}>
            <ScrollView
                contentContainerStyle={[
                    styles.container,
                    { paddingBottom: insets.bottom + 95 },
                ]}
                showsVerticalScrollIndicator={false}
                refreshControl={
                    <RefreshControl
                        refreshing={refreshing}
                        onRefresh={() => loadReports(true)}
                        tintColor={ThemeTokens.primary}
                    />
                }
            >
                {/* Header: Title + Subtitle on left, Circular document icon on right */}
                <View style={styles.header}>
                    <View style={styles.headerTextContainer}>
                        <Text style={[styles.title, Typography.heading]}>
                            Reports
                        </Text>
                        <Text style={[styles.subtitle, Typography.body]}>
                            Review your saved pothole detection reports.
                        </Text>
                    </View>

                    <View style={styles.headerIcon}>
                        <Ionicons
                            name="document-text-outline"
                            size={20}
                            color={ThemeTokens.primary}
                        />
                    </View>
                </View>

                {/* Summary */}
                <View style={styles.statsRow}>
                    <View style={styles.statCard}>
                        <View style={styles.statCardTop}>
                            <Text style={[styles.statValue, Typography.heading]}>
                                {summary.total_reports}
                            </Text>
                            <View style={styles.savedChip}>
                                <Text style={[styles.savedChipText, Typography.bodySemiBold]}>
                                    Saved
                                </Text>
                            </View>
                        </View>
                        <Text style={[styles.statLabel, Typography.body]}>
                            Total reports
                        </Text>
                    </View>

                    <View style={styles.statCard}>
                        <View style={styles.statCardTop}>
                            <Text style={[styles.statValue, Typography.heading, { color: ThemeTokens.primary }]}>
                                {summary.total_potholes_detected}
                            </Text>
                            <View style={styles.activeChip}>
                                <Text style={[styles.activeChipText, Typography.bodySemiBold]}>
                                    Active
                                </Text>
                            </View>
                        </View>
                        <Text style={[styles.statLabel, Typography.body]}>
                            Potholes detected
                        </Text>
                    </View>
                </View>

                {/* Report list heading */}
                <View style={styles.filterHeader}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        All Reports
                    </Text>
                    <Text style={[styles.filterLabel, Typography.body]}>
                        Latest first
                    </Text>
                </View>

                {/* Loading */}
                {loading && (
                    <View style={styles.statusContainer}>
                        <ActivityIndicator
                            size="large"
                            color={ThemeTokens.primary}
                        />
                        <Text style={[styles.statusText, Typography.body]}>
                            Loading your reports...
                        </Text>
                    </View>
                )}

                {/* Error */}
                {!loading && error && (
                    <View style={styles.statusCard}>
                        <Ionicons
                            name="alert-circle-outline"
                            size={32}
                            color={ThemeTokens.destructive}
                        />
                        <Text style={[styles.emptyTitle, Typography.headingSemiBold, { color: ThemeTokens.destructive }]}>
                            Unable to load reports
                        </Text>
                        <Text style={[styles.emptyDescription, Typography.body]}>
                            {error}
                        </Text>

                        <Pressable
                            onPress={() => loadReports()}
                            style={styles.primaryButton}
                        >
                            <Text style={[styles.primaryButtonText, Typography.headingSemiBold]}>
                                Try Again
                            </Text>
                        </Pressable>
                    </View>
                )}

                {/* Empty state */}
                {!loading && !error && reports.length === 0 && (
                    <View style={styles.emptyCard}>
                        <View style={styles.emptyIcon}>
                            <Ionicons
                                name="folder-open-outline"
                                size={36}
                                color={ThemeTokens.primary}
                            />
                        </View>

                        <Text style={[styles.emptyTitle, Typography.headingSemiBold]}>
                            No reports yet
                        </Text>

                        <Text style={[styles.emptyDescription, Typography.body]}>
                            Your saved reports will appear here after you
                            choose to save a pothole observation.
                        </Text>

                        <Pressable
                            onPress={() => router.push('/(tabs)/detect')}
                            style={({ pressed }) => [
                                styles.primaryButton,
                                pressed && styles.pressed,
                            ]}
                        >
                            <Text style={[styles.primaryButtonText, Typography.headingSemiBold]}>
                                Start Detection
                            </Text>
                        </Pressable>
                    </View>
                )}

                {/* Report cards */}
                {!loading && !error && reports.length > 0 && (
                    <View style={styles.reportList}>
                        {reports.map(renderReportCard)}

                        {hasMore && (
                            <Pressable
                                onPress={loadMoreReports}
                                disabled={loadingMore}
                                style={styles.loadMoreButton}
                            >
                                {loadingMore ? (
                                    <ActivityIndicator
                                        color={ThemeTokens.primary}
                                    />
                                ) : (
                                    <Text style={[styles.loadMoreText, Typography.headingSemiBold]}>
                                        Load more reports
                                    </Text>
                                )}
                            </Pressable>
                        )}
                    </View>
                )}

                {/* Report information */}
                <View style={styles.infoCard}>
                    <Text style={[styles.infoTitle, Typography.headingSemiBold]}>
                        About your reports
                    </Text>

                    <Text style={[styles.infoDescription, Typography.body]}>
                        Each saved report contains its analyzed image,
                        detected pothole count, confidence scores,
                        observation date, and GPS location when available.
                    </Text>
                </View>

                <Text style={[styles.footer, Typography.body]}>
                    Pothole Detection and GPS-Assisted Mapping System Using YOLOv8
                </Text>
            </ScrollView>
        </SafeAreaView>
    );
}

const styles = StyleSheet.create({
    safeArea: {
        flex: 1,
        backgroundColor: ThemeTokens.background,
    },
    container: {
        padding: Spacing.four,
        paddingBottom: Spacing.six,
    },
    header: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: Spacing.four,
        marginTop: Spacing.two,
    },
    headerTextContainer: {
        flex: 1,
        paddingRight: Spacing.two,
    },
    title: {
        fontSize: 28,
        color: ThemeTokens.text,
        letterSpacing: -0.6,
    },
    subtitle: {
        fontSize: 14,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    headerIcon: {
        width: ThemeTokens.iconButtonSize,
        height: ThemeTokens.iconButtonSize,
        borderRadius: ThemeTokens.iconButtonSize / 2,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        alignItems: 'center',
        justifyContent: 'center',
    },
    statsRow: {
        flexDirection: 'row',
        gap: 12,
        marginBottom: Spacing.four,
    },
    statCard: {
        flex: 1,
        padding: Spacing.four,
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
    },
    statCardTop: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
    },
    savedChip: {
        backgroundColor: 'rgba(255, 179, 71, 0.15)',
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: 10,
        flexShrink: 0,
    },
    savedChipText: {
        color: ThemeTokens.accent,
        fontSize: 11,
    },
    activeChip: {
        backgroundColor: ThemeTokens.tagBg,
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: 10,
        flexShrink: 0,
    },
    activeChipText: {
        color: ThemeTokens.tagText,
        fontSize: 11,
    },
    statValue: {
        fontSize: 28,
        color: ThemeTokens.text,
    },
    statLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    filterHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: Spacing.three,
        marginTop: Spacing.one,
    },
    sectionTitle: {
        fontSize: 18,
        color: ThemeTokens.text,
    },
    filterLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    statusContainer: {
        paddingVertical: Spacing.six,
        alignItems: 'center',
        gap: Spacing.two,
    },
    statusText: {
        fontSize: 13,
        color: ThemeTokens.textMuted,
    },
    statusCard: {
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        padding: Spacing.four,
        alignItems: 'center',
        gap: Spacing.two,
    },
    emptyCard: {
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        padding: Spacing.five,
        alignItems: 'center',
    },
    emptyIcon: {
        width: 64,
        height: 64,
        borderRadius: 20,
        backgroundColor: ThemeTokens.elevated,
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: Spacing.three,
    },
    emptyTitle: {
        fontSize: 18,
        color: ThemeTokens.text,
        marginBottom: Spacing.two,
        textAlign: 'center',
    },
    emptyDescription: {
        fontSize: 13,
        lineHeight: 20,
        color: ThemeTokens.textMuted,
        textAlign: 'center',
        marginBottom: Spacing.four,
    },
    primaryButton: {
        height: ThemeTokens.buttonHeight,
        paddingHorizontal: Spacing.four,
        borderRadius: ThemeTokens.buttonHeight / 2,
        backgroundColor: ThemeTokens.primary,
        alignItems: 'center',
        justifyContent: 'center',
        width: '100%',
    },
    primaryButtonText: {
        color: ThemeTokens.primaryDark,
        fontSize: 15,
    },
    pressed: {
        opacity: 0.8,
    },
    reportList: {
        gap: Spacing.three,
    },
    reportCard: {
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        padding: Spacing.four,
    },
    cardTopRow: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'flex-start',
        marginBottom: Spacing.three,
    },
    cardTopLeft: {
        flex: 1,
        paddingRight: Spacing.two,
    },
    reportTitle: {
        fontSize: 15,
        color: ThemeTokens.text,
    },
    sourceBadge: {
        backgroundColor: ThemeTokens.tagBg,
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: ThemeTokens.tagRadius,
        alignSelf: 'flex-start',
        marginTop: 6,
    },
    sourceBadgeText: {
        fontSize: 11,
        color: ThemeTokens.tagText,
    },
    deleteButton: {
        width: ThemeTokens.iconButtonSize,
        height: ThemeTokens.iconButtonSize,
        borderRadius: ThemeTokens.iconButtonSize / 2,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        alignItems: 'center',
        justifyContent: 'center',
    },
    disabledButton: {
        opacity: 0.35,
    },
    cardContent: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: Spacing.three,
    },
    thumbnail: {
        width: 90,
        height: 90,
        borderRadius: 18,
        backgroundColor: ThemeTokens.elevated,
    },
    metricsContainer: {
        flex: 1,
        flexDirection: 'row',
        justifyContent: 'space-around',
        alignItems: 'center',
    },
    metricColumn: {
        alignItems: 'flex-start',
    },
    metricValue: {
        fontSize: 24,
        color: ThemeTokens.text,
    },
    confidenceValue: {
        color: ThemeTokens.primary,
    },
    metricLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    cardFooter: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        borderTopWidth: 1,
        borderTopColor: 'rgba(255, 255, 255, 0.06)',
        marginTop: Spacing.three,
        paddingTop: Spacing.three,
        gap: 8,
    },
    locationContainer: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
        flex: 1,
    },
    locationText: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        flex: 1,
    },
    viewDetails: {
        fontSize: 13,
        color: ThemeTokens.primary,
    },
    loadMoreButton: {
        height: ThemeTokens.buttonHeight,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        borderRadius: ThemeTokens.buttonHeight / 2,
        backgroundColor: ThemeTokens.elevated,
        alignItems: 'center',
        justifyContent: 'center',
    },
    loadMoreText: {
        fontSize: 14,
        color: ThemeTokens.primary,
    },
    infoCard: {
        padding: Spacing.four,
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        marginTop: Spacing.four,
    },
    infoTitle: {
        fontSize: 15,
        color: ThemeTokens.text,
        marginBottom: Spacing.two,
    },
    infoDescription: {
        fontSize: 13,
        lineHeight: 20,
        color: ThemeTokens.textMuted,
    },
    footer: {
        fontSize: 11,
        lineHeight: 17,
        textAlign: 'center',
        marginTop: Spacing.four,
        color: ThemeTokens.textMuted,
    },
});
