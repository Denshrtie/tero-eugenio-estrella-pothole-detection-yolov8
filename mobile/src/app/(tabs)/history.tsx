
import { useCallback, useState } from 'react';
import {
    ActivityIndicator,
    Alert,
    FlatList,
    Image,
    Pressable,
    RefreshControl,
    StyleSheet,
    Text,
    View,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import { useRouter, useFocusEffect } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';

import { Spacing, ThemeTokens, Typography } from '@/constants/theme';
import {
    getObservations,
    getObservationImageUrl,
    deleteObservation,
    type Observation,
} from '@/services/observationService';

const PAGE_SIZE = 20;

export default function HistoryScreen() {
    const router = useRouter();
    const insets = useSafeAreaInsets();

    const [observations, setObservations] = useState<Observation[]>([]);
    const [total, setTotal] = useState(0);
    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);
    const [loadingMore, setLoadingMore] = useState(false);
    const [hasMore, setHasMore] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [deletingIds, setDeletingIds] = useState<Set<number>>(new Set());

    const loadObservations = useCallback(async (refresh = false) => {
        try {
            setError(null);

            if (refresh) {
                setRefreshing(true);
            } else {
                setLoading(true);
            }

            const result = await getObservations(PAGE_SIZE, 0);

            setObservations(result.observations);
            setTotal(result.total);
            setHasMore(result.has_more);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to load observation history.'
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

    const loadMore = async () => {
        if (loadingMore || loading || !hasMore || error || deletingIds.size > 0) {
            return;
        }

        try {
            setLoadingMore(true);

            const result = await getObservations(
                PAGE_SIZE,
                observations.length
            );

            setObservations(previous => [
                ...previous,
                ...result.observations,
            ]);

            setTotal(result.total);
            setHasMore(result.has_more);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to load more observations.'
            );
        } finally {
            setLoadingMore(false);
        }
    };

    const handleDeleteObservation = (item: Observation) => {
        if (deletingIds.has(item.id)) {
            return;
        }

        Alert.alert(
            'Delete Observation',
            `Are you sure you want to permanently delete this observation and its associated images? This action cannot be undone.`,
            [
                {
                    text: 'Cancel',
                    style: 'cancel',
                },
                {
                    text: 'Delete',
                    style: 'destructive',
                    onPress: async () => {
                        setDeletingIds(previous => {
                            const next = new Set(previous);
                            next.add(item.id);
                            return next;
                        });

                        try {
                            const result = await deleteObservation(item.id);

                            if (!result.success) {
                                throw new Error(
                                    result.message || 'Unable to delete observation.'
                                );
                            }

                            setObservations(previous =>
                                previous.filter(observation => observation.id !== item.id)
                            );

                            setTotal(previous =>
                                Math.max(0, previous - result.deleted_observations)
                            );

                            Alert.alert(
                                'Observation Deleted',
                                result.message
                            );

                            await loadObservations(true);
                        } catch (err) {
                            Alert.alert(
                                'Deletion Failed',
                                err instanceof Error
                                    ? err.message
                                    : 'Unable to delete this observation.'
                            );
                        } finally {
                            setDeletingIds(previous => {
                                const next = new Set(previous);
                                next.delete(item.id);
                                return next;
                            });
                        }
                    },
                },
            ],
            { cancelable: true }
        );
    };

    const formatDate = (value: string) => {
        const date = new Date(value);

        if (Number.isNaN(date.getTime())) {
            return 'Unknown date';
        }

        return date.toLocaleString(undefined, {
            year: 'numeric',
            month: 'short',
            day: 'numeric',
            hour: 'numeric',
            minute: '2-digit',
        });
    };

    const formatConfidence = (value: number | null) => {
        if (value === null) {
            return 'N/A';
        }

        return `${(value * 100).toFixed(1)}%`;
    };

    const renderObservation = ({ item }: { item: Observation }) => {
        const isDeleting = deletingIds.has(item.id);

        return (
            <View style={styles.observationCard}>
                {/* Card Top Row: Date title + Source pill on left, Circular delete on right */}
                <View style={styles.cardTopRow}>
                    <View style={styles.cardTopLeft}>
                        <Text style={[styles.observationTitle, Typography.headingSemiBold]}>
                            {formatDate(item.observed_at)}
                        </Text>
                        <View style={styles.sourceBadge}>
                            <Text style={[styles.sourceBadgeText, Typography.bodySemiBold]}>
                                {item.source === 'camera' ? 'Camera' : 'Gallery'}
                            </Text>
                        </View>
                    </View>

                    <Pressable
                        onPress={() => handleDeleteObservation(item)}
                        disabled={isDeleting}
                        accessibilityRole="button"
                        accessibilityLabel="Delete observation"
                        style={({ pressed }) => [
                            styles.deleteButton,
                            pressed && styles.pressed,
                            isDeleting && styles.disabled,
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
                    onPress={() =>
                        router.push({
                            pathname: '/observation/[id]',
                            params: { id: String(item.id) },
                        })
                    }
                    disabled={isDeleting}
                    style={({ pressed }) => [
                        pressed && styles.pressed,
                        isDeleting && styles.disabled,
                    ]}
                >
                    <View style={styles.cardContent}>
                        <Image
                            source={{ uri: getObservationImageUrl(item.id) }}
                            style={styles.thumbnail}
                            resizeMode="cover"
                        />

                        <View style={styles.metricsContainer}>
                            <View style={styles.metricColumn}>
                                <Text style={[styles.metricValue, Typography.heading]}>
                                    {item.pothole_count}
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
                                    {formatConfidence(item.average_confidence)}
                                </Text>
                                <Text style={[styles.metricLabel, Typography.body]}>
                                    Avg. confidence
                                </Text>
                            </View>
                        </View>
                    </View>

                    {/* Card Footer: GPS location + View details */}
                    <View style={styles.cardFooter}>
                        <View style={styles.locationContainer}>
                            <Ionicons
                                name="location-outline"
                                size={14}
                                color={ThemeTokens.textMuted}
                            />
                            <Text
                                style={[styles.locationText, Typography.body]}
                                numberOfLines={1}
                            >
                                {item.latitude !== null && item.longitude !== null
                                    ? 'GPS location available'
                                    : 'No GPS coordinates'}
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
            <FlatList
                data={observations}
                keyExtractor={item => String(item.id)}
                renderItem={renderObservation}
                contentContainerStyle={[
                    styles.container,
                    { paddingBottom: insets.bottom + 95 },
                ]}
                showsVerticalScrollIndicator={false}
                refreshControl={
                    <RefreshControl
                        refreshing={refreshing}
                        onRefresh={() => loadObservations(true)}
                        tintColor={ThemeTokens.primary}
                    />
                }
                onEndReached={loadMore}
                onEndReachedThreshold={0.4}
                ListHeaderComponent={
                    <View>
                        {/* Header: Title + Subtitle on left, Time circular icon on right */}
                        <View style={styles.header}>
                            <View style={styles.headerTextContainer}>
                                <Text style={[styles.title, Typography.heading]}>
                                    History
                                </Text>
                                <Text style={[styles.subtitle, Typography.body]}>
                                    Review your previous pothole detections.
                                </Text>
                            </View>

                            <View style={styles.headerIcon}>
                                <Ionicons
                                    name="time-outline"
                                    size={20}
                                    color={ThemeTokens.primary}
                                />
                            </View>
                        </View>

                        {/* Stats Row */}
                        <View style={styles.statsRow}>
                            <View style={styles.statCard}>
                                <Text style={[styles.statValue, Typography.heading]}>
                                    {total}
                                </Text>
                                <Text style={[styles.statLabel, Typography.body]}>
                                    Total observations
                                </Text>
                            </View>

                            <View style={styles.statCard}>
                                <Text style={[styles.statValue, Typography.heading]}>
                                    {observations.reduce(
                                        (sum, item) => sum + item.pothole_count,
                                        0
                                    )}
                                </Text>
                                <Text style={[styles.statLabel, Typography.body]}>
                                    Potholes loaded
                                </Text>
                            </View>
                        </View>

                        {/* Section Header */}
                        <View style={styles.sectionHeader}>
                            <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                                All Observations
                            </Text>
                            <Text style={[styles.sectionSubtitle, Typography.body]}>
                                Latest first
                            </Text>
                        </View>

                        {error && (
                            <View style={styles.messageCard}>
                                <Text style={[styles.messageTitle, Typography.headingSemiBold, { color: ThemeTokens.destructive }]}>
                                    Something went wrong
                                </Text>
                                <Text style={[styles.messageDescription, Typography.body]}>
                                    {error}
                                </Text>

                                <Pressable
                                    onPress={() => loadObservations(true)}
                                    style={styles.retryButton}
                                >
                                    <Text style={[styles.retryButtonText, Typography.headingSemiBold]}>
                                        Try again
                                    </Text>
                                </Pressable>
                            </View>
                        )}

                        {loading && observations.length === 0 && (
                            <View style={styles.centerMessage}>
                                <ActivityIndicator size="large" color={ThemeTokens.primary} />
                                <Text style={[styles.messageDescription, Typography.body]}>
                                    Loading your observations...
                                </Text>
                            </View>
                        )}

                        {!loading && !error && observations.length === 0 && (
                            <View style={styles.messageCard}>
                                <Ionicons
                                    name="folder-open-outline"
                                    size={36}
                                    color={ThemeTokens.primary}
                                />
                                <Text style={[styles.messageTitle, Typography.headingSemiBold]}>
                                    No observations yet
                                </Text>
                                <Text style={[styles.messageDescription, Typography.body]}>
                                    Your saved pothole detections will appear here after
                                    you complete an image detection.
                                </Text>
                            </View>
                        )}
                    </View>
                }
                ListFooterComponent={
                    <View style={styles.listFooter}>
                        {loadingMore && (
                            <ActivityIndicator color={ThemeTokens.primary} />
                        )}

                        {!loadingMore && hasMore && (
                            <Pressable onPress={loadMore}>
                                <Text style={[styles.loadMoreText, Typography.headingSemiBold]}>
                                    Load more observations
                                </Text>
                            </Pressable>
                        )}

                        {!loading && observations.length > 0 && !hasMore && (
                            <Text style={[styles.endText, Typography.body]}>
                                You've reached the end of your history.
                            </Text>
                        )}
                    </View>
                }
            />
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
    statValue: {
        fontSize: 28,
        color: ThemeTokens.text,
    },
    statLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    sectionHeader: {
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
    sectionSubtitle: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    observationCard: {
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        padding: Spacing.four,
        marginBottom: Spacing.three,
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
    observationTitle: {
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
    messageCard: {
        borderRadius: ThemeTokens.cardRadius,
        backgroundColor: ThemeTokens.card,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        padding: Spacing.four,
        alignItems: 'center',
        marginTop: Spacing.two,
    },
    messageTitle: {
        fontSize: 17,
        color: ThemeTokens.text,
        marginTop: Spacing.two,
        textAlign: 'center',
    },
    messageDescription: {
        fontSize: 13,
        lineHeight: 20,
        color: ThemeTokens.textMuted,
        textAlign: 'center',
        marginTop: Spacing.two,
    },
    centerMessage: {
        alignItems: 'center',
        padding: Spacing.four,
        gap: Spacing.two,
    },
    retryButton: {
        height: 44,
        paddingHorizontal: Spacing.four,
        borderRadius: 22,
        backgroundColor: ThemeTokens.primary,
        alignItems: 'center',
        justifyContent: 'center',
        marginTop: Spacing.three,
    },
    retryButtonText: {
        color: ThemeTokens.primaryDark,
        fontSize: 13,
    },
    listFooter: {
        alignItems: 'center',
        paddingVertical: Spacing.three,
    },
    loadMoreText: {
        fontSize: 13,
        color: ThemeTokens.primary,
        padding: Spacing.two,
    },
    endText: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    pressed: {
        opacity: 0.75,
    },
    disabled: {
        opacity: 0.5,
    },
});
