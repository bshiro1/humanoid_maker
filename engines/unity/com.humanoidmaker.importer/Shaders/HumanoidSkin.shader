// Made for characters of Humanoid Maker. One shader for the Universal and the Built-in pipeline.
Shader "Humanoid Maker/Skin"
{
    Properties
    {
        [MainTexture] _BaseMap("Colour", 2D) = "white" {}
        [MainColor] _BaseColor("Tint", Color) = (1, 1, 1, 1)
        [Normal] _BumpMap("Normal", 2D) = "bump" {}
        _BumpScale("Normal strength", Range(0, 2)) = 1
        _MaskMap("Mask (metal, occlusion, -, smoothness)", 2D) = "white" {}
        _Smoothness("Smoothness", Range(0, 1)) = 1
        _Occlusion("Occlusion", Range(0, 1)) = 1
        _Specular("Shine", Range(0, 2)) = 1
        _SpecularMap("Shine map (alpha)", 2D) = "white" {}
        [HideInInspector] _HasSpecular("", Float) = 0
        [Header(Light under the skin)] _ScatterMap("Curvature, thickness, share", 2D) = "black" {}
        _ScatterRadius("Radius per colour in millimetres", Vector) = (2.3, 0.9, 0.5, 0)
        _Scatter("Softness", Range(0, 3)) = 1.3
        _Translucency("Ears against the light", Range(0, 2)) = 0.8
        [Header(Folds of the expression)] [Normal] _FoldNormal("Normal with all folds", 2D) = "bump" {}
        _FoldMask("Where which folds are", 2D) = "black" {}
        _FoldStrength("Depth", Range(0, 1)) = 1
        [HideInInspector] _Folds("", Float) = 0
        [HideInInspector] _FoldLeft("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _FoldRight("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _Cutoff("Alpha cutoff", Range(0, 1)) = 0
        [HideInInspector] _Cull("Cull", Float) = 2
    }
    SubShader
    {
        PackageRequirements { "com.unity.render-pipelines.universal" }
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_SKIN
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile _ _FORWARD_PLUS _CLUSTER_LIGHT_LOOP
            #pragma multi_compile_fog
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On
            Cull [_Cull]
            ColorMask 0
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmShadowVert
            #pragma fragment HmDepthFrag
            #define HM_SKIN
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On
            Cull [_Cull]
            ColorMask R
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmDepthFrag
            #define HM_SKIN
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode" = "DepthNormals" }
            ZWrite On
            Cull [_Cull]
            ZTest LEqual
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmNormalFrag
            #define HM_SKIN
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Tags { "LightMode" = "ForwardBase" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_SKIN
            #pragma multi_compile_fwdbase
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "ForwardAdd" }
            Cull [_Cull]
            Blend One One
            ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_SKIN
            #pragma multi_compile_fwdadd_fullshadows
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "ShadowCaster" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmShadowVert
            #pragma fragment HmShadowFrag
            #define HM_SKIN
            #pragma multi_compile_shadowcaster
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
    }
}
