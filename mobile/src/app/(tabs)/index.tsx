import { useCallback, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import { router, useFocusEffect } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';

import { ThemeTokens, Typography, Spacing } from '@/constants/theme';
import { getReportsSummary, type ReportSummary } from '@/services/reportService';

export default function HomeScreen() {
  const insets = useSafeAreaInsets();

  const [summary, setSummary] = useState<ReportSummary>({
    total_reports: 0,
    total_potholes_detected: 0,
    total_observations: 0,
  });
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  const fetchSummary = useCallback(async (isRefresh = false) => {
    try {
      if (isRefresh) {
        setRefreshing(true);
      }
      const data = await getReportsSummary();
      setSummary(data);
    } catch (err) {
      console.warn('Failed to fetch reports summary:', err);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      fetchSummary();
    }, [fetchSummary])
  );

  return (
    <SafeAreaView
      style={[styles.safeArea, { backgroundColor: ThemeTokens.background }]}
      edges={['top']}
    >
      <ScrollView
        showsVerticalScrollIndicator={false}
        contentContainerStyle={[
          styles.container,
          { paddingBottom: insets.bottom + 95 },
        ]}
        refreshControl={
          <RefreshControl
            refreshing={refreshing}
            onRefresh={() => fetchSummary(true)}
            tintColor={ThemeTokens.primary}
            colors={[ThemeTokens.primary]}
          />
        }
      >
        {/* Top Header */}
        <View style={styles.header}>
          <Text style={[styles.headerSubtitle, Typography.bodyMedium]}>
            YOLOv8 Real-Time Road Inspector
          </Text>
          <View style={styles.onlineBadge}>
            <View style={styles.onlineDot} />
            <Text style={[styles.onlineBadgeText, Typography.bodySemiBold]} allowFontScaling={false}>
              Online
            </Text>
          </View>
        </View>

        {/* Hero Card */}
        <View style={styles.heroCard}>
          <View style={styles.heroTag}>
            <Text style={[styles.heroTagText, Typography.bodySemiBold]} allowFontScaling={false}>
              System v2.0
            </Text>
          </View>

          <Text style={[styles.heroTitle, Typography.heading]}>
            Detect. Map.{'\n'}Report Hazards.
          </Text>

          <Text style={[styles.heroDescription, Typography.body]}>
            Capture road imagery, run YOLOv8 pothole detection, map GPS coordinates, and submit reports seamlessly.
          </Text>

          <Pressable
            onPress={() => router.push('/detect')}
            style={({ pressed }) => [
              styles.primaryButton,
              pressed && styles.pressed,
            ]}
          >
            <Text
              style={[styles.primaryButtonText, Typography.headingSemiBold]}
              allowFontScaling={false}
              numberOfLines={1}
            >
              Start Detection
            </Text>
            <Ionicons name="arrow-forward" size={18} color={ThemeTokens.primaryDark} />
          </Pressable>
        </View>

        {/* Overview Stats */}
        <View style={styles.sectionHeaderRow}>
          <Text style={[styles.sectionTitle, Typography.heading, { flex: 1 }]}>
            System Overview
          </Text>
          {loading && <ActivityIndicator size="small" color={ThemeTokens.primary} />}
        </View>

        <View style={styles.statsGrid}>
          {/* Stat 1: Potholes Detected */}
          <View style={styles.statCard}>
            <View style={styles.statCardTop}>
              <View style={[styles.statIconBadge, { backgroundColor: ThemeTokens.tagBg }]}>
                <Ionicons name="warning-outline" size={18} color={ThemeTokens.primary} />
              </View>
              <View style={styles.activeChip}>
                <Text style={[styles.activeChipText, Typography.bodySemiBold]} allowFontScaling={false}>
                  Active
                </Text>
              </View>
            </View>
            <Text style={[styles.statNumber, Typography.heading, { color: ThemeTokens.primary }]}>
              {loading ? '—' : summary.total_potholes_detected.toLocaleString()}
            </Text>
            <Text style={[styles.statLabel, Typography.headingSemiBold]}>
              Potholes Detected
            </Text>
            <Text style={[styles.statCaption, Typography.body]}>
              Total across all observations
            </Text>
          </View>

          {/* Stat 2: Reports Submitted */}
          <View style={styles.statCard}>
            <View style={styles.statCardTop}>
              <View style={[styles.statIconBadge, { backgroundColor: 'rgba(255, 179, 71, 0.15)' }]}>
                <Ionicons name="document-text-outline" size={18} color={ThemeTokens.accent} />
              </View>
              <View style={styles.savedChip}>
                <Text style={[styles.savedChipText, Typography.bodySemiBold]} allowFontScaling={false}>
                  Saved
                </Text>
              </View>
            </View>
            <Text style={[styles.statNumber, Typography.heading, { color: ThemeTokens.text }]}>
              {loading ? '—' : summary.total_reports.toLocaleString()}
            </Text>
            <Text style={[styles.statLabel, Typography.headingSemiBold]}>
              Reports Submitted
            </Text>
            <Text style={[styles.statCaption, Typography.body]}>
              Saved in verified records
            </Text>
          </View>
        </View>

        {/* Quick Access Navigation */}
        <Text style={[styles.sectionTitle, Typography.heading, { marginTop: 8 }]}>
          Quick Access
        </Text>

        <View style={styles.quickAccessList}>
          <Pressable
            onPress={() => router.push('/map')}
            style={({ pressed }) => [
              styles.quickCard,
              pressed && styles.pressed,
            ]}
          >
            <View style={styles.quickIconCircle}>
              <Ionicons name="location-outline" size={20} color={ThemeTokens.primary} />
            </View>
            <View style={styles.quickTextContainer}>
              <Text style={[styles.quickTitle, Typography.headingSemiBold]}>
                Interactive Map
              </Text>
              <Text style={[styles.quickDescription, Typography.body]}>
                View verified pothole coordinates and GPS status
              </Text>
            </View>
            <Ionicons name="chevron-forward-outline" size={20} color={ThemeTokens.textMuted} />
          </Pressable>

          <Pressable
            onPress={() => router.push('/reports')}
            style={({ pressed }) => [
              styles.quickCard,
              pressed && styles.pressed,
            ]}
          >
            <View style={styles.quickIconCircle}>
              <Ionicons name="document-text-outline" size={20} color={ThemeTokens.primary} />
            </View>
            <View style={styles.quickTextContainer}>
              <Text style={[styles.quickTitle, Typography.headingSemiBold]}>
                Submitted Reports
              </Text>
              <Text style={[styles.quickDescription, Typography.body]}>
                Inspect and manage official hazard reports
              </Text>
            </View>
            <Ionicons name="chevron-forward-outline" size={20} color={ThemeTokens.textMuted} />
          </Pressable>

          <Pressable
            onPress={() => router.push('/history')}
            style={({ pressed }) => [
              styles.quickCard,
              pressed && styles.pressed,
            ]}
          >
            <View style={styles.quickIconCircle}>
              <Ionicons name="time-outline" size={20} color={ThemeTokens.primary} />
            </View>
            <View style={styles.quickTextContainer}>
              <Text style={[styles.quickTitle, Typography.headingSemiBold]}>
                Observation History
              </Text>
              <Text style={[styles.quickDescription, Typography.body]}>
                Review past captures and detection coordinate logs
              </Text>
            </View>
            <Ionicons name="chevron-forward-outline" size={20} color={ThemeTokens.textMuted} />
          </Pressable>
        </View>

        {/* Footer */}
        <Text style={[styles.footerText, Typography.body]}>
          Pothole Detection and GPS-Assisted Mapping System • YOLOv8
        </Text>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
  },
  container: {
    paddingHorizontal: 16,
    paddingTop: 8,
    gap: 16,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 6,
  },
  headerSubtitle: {
    flex: 1,
    marginRight: 10,
    color: ThemeTokens.textMuted,
    fontSize: 13,
    letterSpacing: 0.2,
  },
  onlineBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    flexShrink: 0,
    gap: 6,
    backgroundColor: ThemeTokens.tagBg,
    borderWidth: 1,
    borderColor: ThemeTokens.cardBorder,
    paddingLeft: 12,
    paddingRight: 14,
    paddingVertical: 5,
    borderRadius: ThemeTokens.tagRadius,
  },
  onlineDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: ThemeTokens.primary,
  },
  onlineBadgeText: {
    color: ThemeTokens.tagText,
    fontSize: 11,
    paddingRight: 2,
  },
  heroCard: {
    backgroundColor: ThemeTokens.card,
    borderRadius: ThemeTokens.cardRadius,
    borderWidth: 1,
    borderColor: ThemeTokens.cardBorder,
    padding: 22,
    gap: 14,
  },
  heroTag: {
    alignSelf: 'flex-start',
    backgroundColor: ThemeTokens.tagBg,
    paddingLeft: 10,
    paddingRight: 12,
    paddingVertical: 4,
    borderRadius: ThemeTokens.tagRadius,
  },
  heroTagText: {
    color: ThemeTokens.tagText,
    fontSize: 11,
    paddingRight: 2,
  },
  heroTitle: {
    color: ThemeTokens.text,
    fontSize: 28,
    lineHeight: 34,
    letterSpacing: -0.5,
  },
  heroDescription: {
    color: ThemeTokens.textMuted,
    fontSize: 13,
    lineHeight: 19,
  },
  primaryButton: {
    backgroundColor: ThemeTokens.primary,
    height: ThemeTokens.buttonHeight,
    borderRadius: 26,
    paddingHorizontal: 16,
    flexDirection: 'row',
    gap: 8,
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 4,
  },
  primaryButtonText: {
    color: ThemeTokens.primaryDark,
    fontSize: 15,
    textAlign: 'center',
    paddingRight: 2,
  },
  pressed: {
    opacity: 0.82,
    transform: [{ scale: 0.985 }],
  },
  sectionHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 6,
  },
  sectionTitle: {
    color: ThemeTokens.text,
    fontSize: 18,
    letterSpacing: -0.3,
  },
  statsGrid: {
    flexDirection: 'row',
    gap: 12,
  },
  statCard: {
    flex: 1,
    backgroundColor: ThemeTokens.card,
    borderRadius: ThemeTokens.cardRadius,
    borderWidth: 1,
    borderColor: ThemeTokens.cardBorder,
    padding: 18,
    gap: 4,
  },
  statCardTop: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 6,
  },
  statIconBadge: {
    width: 36,
    height: 36,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  activeChip: {
    backgroundColor: ThemeTokens.tagBg,
    paddingLeft: 10,
    paddingRight: 12,
    paddingVertical: 4,
    borderRadius: 10,
    flexShrink: 0,
  },
  activeChipText: {
    color: ThemeTokens.tagText,
    fontSize: 11,
    paddingRight: 2,
  },
  savedChip: {
    backgroundColor: 'rgba(255, 179, 71, 0.15)',
    paddingLeft: 10,
    paddingRight: 12,
    paddingVertical: 4,
    borderRadius: 10,
    flexShrink: 0,
  },
  savedChipText: {
    color: ThemeTokens.accent,
    fontSize: 11,
    paddingRight: 2,
  },
  statNumber: {
    fontSize: 32,
    letterSpacing: -1,
  },
  statLabel: {
    color: ThemeTokens.text,
    fontSize: 13,
    marginTop: 2,
  },
  statCaption: {
    color: ThemeTokens.textMuted,
    fontSize: 11,
    lineHeight: 15,
  },
  quickAccessList: {
    gap: 10,
  },
  quickCard: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: ThemeTokens.card,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: ThemeTokens.cardBorder,
    padding: 16,
    gap: 14,
  },
  quickIconCircle: {
    width: 44,
    height: 44,
    borderRadius: 14,
    backgroundColor: ThemeTokens.elevated,
    alignItems: 'center',
    justifyContent: 'center',
  },
  quickTextContainer: {
    flex: 1,
    gap: 3,
  },
  quickTitle: {
    color: ThemeTokens.text,
    fontSize: 14,
  },
  quickDescription: {
    color: ThemeTokens.textMuted,
    fontSize: 12,
    lineHeight: 16,
  },
  footerText: {
    color: ThemeTokens.textMuted,
    fontSize: 11,
    textAlign: 'center',
    lineHeight: 16,
    marginTop: 8,
  },
});
