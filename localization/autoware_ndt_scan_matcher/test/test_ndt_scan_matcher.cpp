// Copyright 2026 Autoware Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "test_util.hpp"

#include <autoware/ndt_scan_matcher/ndt_backend_loader.hpp>
#include <autoware/ndt_scan_matcher/ndt_scan_matcher.hpp>

#include <autoware_map_msgs/msg/point_cloud_map_cell_with_id.hpp>

#include <gtest/gtest.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using autoware::ndt_scan_matcher::ConvergedParamType;
using autoware::ndt_scan_matcher::CovarianceEstimationType;
using autoware::ndt_scan_matcher::HyperParameters;
using autoware::ndt_scan_matcher::MapUpdateModule;
using autoware::ndt_scan_matcher::NdtScanMatcher;
using autoware::ndt_scan_matcher::NdtScanMatcherError;
using autoware::ndt_scan_matcher::Particle;
using autoware::ndt_scan_matcher::ScanMatchInput;
using Cells = MapUpdateModule::GetDifferentialPointCloudMap::Response;

HyperParameters make_default_config()
{
  HyperParameters config{};
  config.frame.base_frame = "base_link";
  config.frame.ndt_base_frame = "ndt_base_link";
  config.frame.map_frame = "map";
  config.sensor_points.timeout_sec = 1.0;
  config.sensor_points.required_distance = 10.0;
  config.validation.initial_to_result_distance_tolerance_m = 3.0;
  config.validation.critical_upper_bound_exe_time_ms = 100.0;
  config.validation.skipping_publish_num = 5;
  config.ndt.trans_epsilon = 0.01;
  config.ndt.step_size = 0.1;
  config.ndt.resolution = 2.0F;
  config.ndt.max_iterations = 30;
  config.ndt.num_threads = 1;
  config.ndt.regularization_scale_factor = 0.0F;
  return config;
}

// The "ndt_omp" backend with these parameters, loaded with pluginlib as the node does.
autoware::ndt_scan_matcher::NdtBackend::SharedPtr make_backend(
  const autoware::ndt_scan_matcher::NdtParams & params = make_default_config().ndt)
{
  auto backend = autoware::ndt_scan_matcher::load_ndt_backend("ndt_omp");
  backend->initialize(params);
  return backend;
}

// The x position of a map cell, by its numeric id. The cells are far enough apart that a scan
// matches one of them only.
double cell_x(const std::string & id)
{
  constexpr double cell_spacing = 100.0;  // [m]
  return std::stod(id) * cell_spacing;
}

// Map cells as MapUpdateModule fetches them; every added cell holds the sample cubic pcd, moved
// to its cell_x().
Cells::ConstSharedPtr make_cells(
  const std::vector<std::string> & ids_to_add, const std::vector<std::string> & ids_to_remove)
{
  auto cells = std::make_shared<Cells>();
  for (const auto & id : ids_to_add) {
    pcl::PointCloud<pcl::PointXYZ> points = make_sample_half_cubic_pcd();
    for (auto & point : points) {
      point.x += static_cast<float>(cell_x(id));
    }
    autoware_map_msgs::msg::PointCloudMapCellWithID cell;
    cell.cell_id = id;
    pcl::toROSMsg(points, cell.pointcloud);
    cells->new_pointcloud_with_ids.push_back(cell);
  }
  cells->ids_to_remove = ids_to_remove;
  return cells;
}

MapUpdateModule::NdtUpdate make_rebuild(const std::vector<std::string> & ids)
{
  return MapUpdateModule::NdtUpdate{true, make_cells(ids, {})};
}

MapUpdateModule::NdtUpdate make_differential_update(
  const std::vector<std::string> & ids_to_add, const std::vector<std::string> & ids_to_remove)
{
  return MapUpdateModule::NdtUpdate{false, make_cells(ids_to_add, ids_to_remove)};
}

// The sample cubic pcd thinned out like a sensor scan; it matches the map of make_cells().
pcl::PointCloud<pcl::PointXYZ>::ConstPtr make_scan()
{
  auto scan = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  pcl::VoxelGrid<pcl::PointXYZ> voxel_grid;
  voxel_grid.setInputCloud(make_sample_half_cubic_pcd().makeShared());
  voxel_grid.setLeafSize(1.0, 1.0, 1.0);
  voxel_grid.filter(*scan);
  return scan;
}

geometry_msgs::msg::Pose make_pose(const double x, const double y, const double z)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = z;
  pose.orientation.w = 1.0;
  return pose;
}

geometry_msgs::msg::PoseWithCovariance make_pose_with_covariance(const double x, const double y)
{
  geometry_msgs::msg::PoseWithCovariance pose;
  pose.pose = make_pose(x, y, 0.0);
  pose.covariance[0] = 0.25;
  pose.covariance[7] = 0.25;
  pose.covariance[14] = 0.0025;
  pose.covariance[21] = 0.0006853891909122467;
  pose.covariance[28] = 0.0006853891909122467;
  pose.covariance[35] = 0.06853891909122467;
  return pose;
}

bool holds_no_map(NdtScanMatcher & scan_matcher)
{
  const auto result = scan_matcher.align(make_scan(), make_pose(0.0, 0.0, 0.0), std::nullopt);
  return !result.has_value() && result.error() == NdtScanMatcherError::MAP_NOT_SET;
}

// Whether a scan taken at the cell converges, which needs the cell in the map.
bool matches_cell(NdtScanMatcher & scan_matcher, const std::string & id)
{
  const auto result =
    scan_matcher.align(make_scan(), make_pose(cell_x(id) + 0.5, 0.3, 0.0), std::nullopt);
  return result.has_value() && result->is_converged;
}

HyperParameters make_initial_pose_estimation_config(const int64_t particles_num)
{
  HyperParameters config = make_default_config();
  config.initial_pose_estimation.particles_num = particles_num;
  config.initial_pose_estimation.n_startup_trials = 2;
  return config;
}

// make_scan() as the sensor sends it, already in base_link.
sensor_msgs::msg::PointCloud2 make_scan_msg()
{
  sensor_msgs::msg::PointCloud2 msg;
  pcl::toROSMsg(*make_scan(), msg);
  msg.header.frame_id = "base_link";
  msg.header.stamp.sec = 1;
  return msg;
}

// Inputs for a scan from make_scan_msg() received right away, with no initial pose.
ScanMatchInput make_scan_input(const bool is_activated)
{
  ScanMatchInput input;
  input.now.sec = 1;
  input.sensor_to_base_link = Eigen::Matrix4f::Identity();
  input.is_activated = is_activated;
  return input;
}

// A scan reaching the activation check is kept for the initial pose estimation.
void keep_scan(NdtScanMatcher & scan_matcher)
{
  scan_matcher.scan_match(make_scan_msg(), make_scan_input(false));
}

pcl::PointCloud<pcl::PointXYZ> make_points_at_heights(const std::vector<float> & heights)
{
  pcl::PointCloud<pcl::PointXYZ> points;
  for (const float z : heights) {
    points.push_back(pcl::PointXYZ(1.0F, 1.0F, z));
  }
  return points;
}
}  // namespace

TEST(NdtScanMatcher, HoldsNoMapBeforeFirstUpdate)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());

  EXPECT_TRUE(holds_no_map(scan_matcher));
}

TEST(NdtScanMatcher, LoadsCellsOnRebuild)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());

  scan_matcher.update_map(make_rebuild({"0"}));

  EXPECT_TRUE(matches_cell(scan_matcher, "0"));
}

TEST(NdtScanMatcher, ReplacesMapOnRebuild)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  scan_matcher.update_map(make_rebuild({"1"}));

  EXPECT_TRUE(matches_cell(scan_matcher, "1"));
  EXPECT_FALSE(matches_cell(scan_matcher, "0"));
}

TEST(NdtScanMatcher, LeavesMapEmptyWhenRebuildHasNoCells)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  scan_matcher.update_map(MapUpdateModule::NdtUpdate{true, nullptr});

  EXPECT_TRUE(holds_no_map(scan_matcher));
}

// A differential update builds on the map of the preceding rebuild.
TEST(NdtScanMatcher, AddsCellsOnDifferentialUpdate)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  scan_matcher.update_map(make_differential_update({"1"}, {}));

  EXPECT_TRUE(matches_cell(scan_matcher, "0"));
  EXPECT_TRUE(matches_cell(scan_matcher, "1"));
}

TEST(NdtScanMatcher, RemovesCellsOnDifferentialUpdate)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0", "1"}));

  scan_matcher.update_map(make_differential_update({}, {"0"}));

  EXPECT_TRUE(matches_cell(scan_matcher, "1"));
  EXPECT_FALSE(matches_cell(scan_matcher, "0"));
}

TEST(NdtScanMatcher, ReportsBuildTimeWhenCellsAreApplied)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());

  const auto exe_time = scan_matcher.update_map(make_rebuild({"0"}));

  EXPECT_TRUE(exe_time.has_value());
}

TEST(NdtScanMatcher, ReportsNoBuildTimeWhenRebuildHasNoCells)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());

  const auto exe_time = scan_matcher.update_map(MapUpdateModule::NdtUpdate{true, nullptr});

  EXPECT_FALSE(exe_time.has_value());
}

// The alignment would converge within the default 30 iterations.
TEST(NdtScanMatcher, KeepsNdtParametersOnRebuild)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.ndt.max_iterations = 1;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));

  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.align(make_scan(), make_pose(0.5, 0.3, 0.0), std::nullopt);
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->is_ok_iteration_num);
}

TEST(NdtScanMatcher, ThrowsWhenDifferentialUpdateHasNoCells)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());

  EXPECT_THROW(
    scan_matcher.update_map(MapUpdateModule::NdtUpdate{false, nullptr}), std::invalid_argument);
}

TEST(NdtScanMatcher, ConvergesToTheMapFromANearbyInitialPose)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.align(make_scan(), make_pose(0.5, 0.3, 0.0), std::nullopt);

  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->is_converged);
  EXPECT_NEAR(result->pose.position.x, 0.0, 0.1);
  EXPECT_NEAR(result->pose.position.y, 0.0, 0.1);
}

TEST(NdtScanMatcher, DoesNotConvergeWhenScoreIsBelowThreshold)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.score_estimation.converged_param_type = ConvergedParamType::TRANSFORM_PROBABILITY;
  config.score_estimation.converged_param_transform_probability = 1.0e9;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.align(make_scan(), make_pose(0.5, 0.3, 0.0), std::nullopt);

  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->is_ok_score);
  EXPECT_FALSE(result->is_converged);
}

TEST(NdtScanMatcher, ReportsConfiguredCovarianceForFixedValue)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.covariance.output_pose_covariance[0] = 0.0225;
  config.covariance.output_pose_covariance[7] = 0.0225;
  config.covariance.covariance_estimation.covariance_estimation_type =
    CovarianceEstimationType::FIXED_VALUE;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.align(make_scan(), make_pose(0.5, 0.3, 0.0), std::nullopt);

  ASSERT_TRUE(result.has_value());
  EXPECT_NEAR(result->covariance[0], 0.0225, 1.0e-4);
  EXPECT_NEAR(result->covariance[7], 0.0225, 1.0e-4);
  EXPECT_FALSE(result->debug.multi_ndt_poses.has_value());
  EXPECT_FALSE(result->debug.multi_initial_poses.has_value());
}

// Each pose array starts with the main alignment, followed by one pose per offset.
TEST(NdtScanMatcher, ReportsMultiNdtPosesForMultiNdtCovariance)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.covariance.output_pose_covariance[0] = 0.0225;
  config.covariance.output_pose_covariance[7] = 0.0225;
  auto & estimation = config.covariance.covariance_estimation;
  estimation.covariance_estimation_type = CovarianceEstimationType::MULTI_NDT;
  estimation.initial_pose_offset_model_x = {0.0, 0.0};
  estimation.initial_pose_offset_model_y = {0.5, -0.5};
  estimation.scale_factor = 1.0;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.align(make_scan(), make_pose(0.5, 0.3, 0.0), std::nullopt);

  ASSERT_TRUE(result.has_value());
  ASSERT_TRUE(result->debug.multi_ndt_poses.has_value());
  ASSERT_TRUE(result->debug.multi_initial_poses.has_value());
  EXPECT_EQ(result->debug.multi_ndt_poses->size(), 3U);
  EXPECT_EQ(result->debug.multi_initial_poses->size(), 3U);
}

TEST(NdtScanMatcher, ScoresNoDebugOutputsWhenMapIsEmpty)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.score_estimation.no_ground_points.enable = true;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));

  const auto scores = scan_matcher.compute_debug_scores(
    make_points_at_heights({0.0F, 1.0F}), make_pose(0.0, 0.0, 0.0), true);

  EXPECT_FALSE(scores.voxel_scores.has_value());
  EXPECT_FALSE(scores.no_ground.has_value());
}

TEST(NdtScanMatcher, ScoresEachPointOnlyWhenRequested)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_default_config(), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto scores = scan_matcher.compute_debug_scores(
    make_points_at_heights({0.0F, 1.0F}), make_pose(0.0, 0.0, 0.0), false);

  EXPECT_FALSE(scores.voxel_scores.has_value());
}

// Points no higher than the margin above the result pose are ground and removed.
TEST(NdtScanMatcher, RemovesGroundPointsForNoGroundScores)  // NOLINT
{
  HyperParameters config = make_default_config();
  config.score_estimation.no_ground_points.enable = true;
  config.score_estimation.no_ground_points.z_margin_for_ground_removal = 0.8;
  NdtScanMatcher scan_matcher(config, make_backend(config.ndt));
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto scores = scan_matcher.compute_debug_scores(
    make_points_at_heights({0.5F, 1.0F, 1.5F, 2.0F}), make_pose(0.0, 0.0, 1.0), false);

  ASSERT_TRUE(scores.no_ground.has_value());
  EXPECT_EQ(scores.no_ground->points_in_map.size(), 1U);
}

TEST(NdtScanMatcher, ReportsMapNotSetWhenEstimatingInitialPoseBeforeFirstUpdate)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_initial_pose_estimation_config(4), make_backend());
  keep_scan(scan_matcher);

  const auto result = scan_matcher.estimate_initial_pose(make_pose_with_covariance(0.5, 0.3));

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), NdtScanMatcherError::MAP_NOT_SET);
}

TEST(NdtScanMatcher, ReportsSensorPointsNotSetWhenEstimatingInitialPoseBeforeAnyScan)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_initial_pose_estimation_config(4), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));

  const auto result = scan_matcher.estimate_initial_pose(make_pose_with_covariance(0.5, 0.3));

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), NdtScanMatcherError::SENSOR_POINTS_NOT_SET);
}

TEST(NdtScanMatcher, SearchesOneParticlePerParticlesNum)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_initial_pose_estimation_config(4), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));
  keep_scan(scan_matcher);

  const auto result = scan_matcher.estimate_initial_pose(make_pose_with_covariance(0.5, 0.3));

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->debug.particles.size(), 4U);
}

TEST(NdtScanMatcher, ReturnsTheResultOfTheBestScoringParticle)  // NOLINT
{
  NdtScanMatcher scan_matcher(make_initial_pose_estimation_config(4), make_backend());
  scan_matcher.update_map(make_rebuild({"0"}));
  keep_scan(scan_matcher);

  const auto result = scan_matcher.estimate_initial_pose(make_pose_with_covariance(0.5, 0.3));

  ASSERT_TRUE(result.has_value());
  const auto & particles = result->debug.particles;
  const auto best = std::max_element(
    particles.begin(), particles.end(),
    [](const Particle & lhs, const Particle & rhs) { return lhs.score < rhs.score; });
  ASSERT_NE(best, particles.end());
  EXPECT_DOUBLE_EQ(result->score, best->score);
  EXPECT_DOUBLE_EQ(result->pose.position.x, best->result_pose.position.x);
  EXPECT_DOUBLE_EQ(result->pose.position.y, best->result_pose.position.y);
}
